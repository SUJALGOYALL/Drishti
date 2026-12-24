"""Build a replayable scene graph from a forward clip and its public ARKitScenes RGB-D assets."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np

from .depth import BASE_MODEL_DIRECTORY, MODEL_DIRECTORY, IndoorDepth
from .perception import YoloDetector
from .scene_context import CameraIntrinsics
from .spatial_geometry import (
    WorldAssociations, confirmed_surface, describe_camera_motion, describe_object, describe_pairs,
    detection_region, horizontal_surface, project_depth, viewer_axes,
)
from .tracking import ObjectTracker


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "clips" / "indoor-forward" / "manifest.json"
SAMPLES = (2, 6, 10, 14, 18, 22, 26)


def archive_index(archive, suffix):
    return {float(Path(name).stem.rsplit("_", 1)[-1]): name
            for name in archive.namelist() if name.endswith(suffix)}


def nearest(times, seconds, tolerance):
    index = int(np.searchsorted(times, seconds))
    choices = times[max(0, index - 1):min(len(times), index + 1)]
    if not len(choices):
        return None
    time = float(min(choices, key=lambda item: abs(item - seconds)))
    return time if abs(time - seconds) <= tolerance else None


def image(archive, name, flags=cv2.IMREAD_COLOR):
    decoded = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), flags)
    if decoded is None:
        raise ValueError(f"Could not decode {name}.")
    return decoded


def compare_rgb(query, reference):
    """Image correlation gives an independent check on clip-to-sensor timing."""
    height, width = reference.shape[:2]
    if abs(query.shape[1] / query.shape[0] - width / height) > 0.03:
        raise ValueError("The replay and RGB reference have different framing or rotation.")
    query = cv2.resize(query, (width, height), interpolation=cv2.INTER_AREA)
    scores = []
    for channel in range(3):
        a = query[4:-4, 4:-4, channel].astype(np.float32)
        b = reference[4:-4, 4:-4, channel].astype(np.float32)
        if min(float(a.std()), float(b.std())) < 4:
            scores.append(0.0)
        else:
            scores.append(float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0]))
    return float(np.mean(scores))


class ArkitReference:
    def __init__(self, folder, cut_start, resources):
        self.cut_start = cut_start
        sampled = folder / "lowres_wide-sampled.zip"
        rgb_name = sampled if sampled.is_file() else folder / "lowres_wide.zip"
        self.rgb = resources.enter_context(zipfile.ZipFile(rgb_name))
        self.depth = resources.enter_context(zipfile.ZipFile(folder / "lowres_depth.zip"))
        self.confidence = resources.enter_context(zipfile.ZipFile(folder / "confidence.zip"))
        self.calibration = resources.enter_context(zipfile.ZipFile(folder / "lowres_wide_intrinsics.zip"))
        rgb_entries = archive_index(self.rgb, ".png")
        depth_entries = archive_index(self.depth, ".png")
        confidence_entries = archive_index(self.confidence, ".png")
        calibration_entries = archive_index(self.calibration, ".pincam")
        self.depth_entries = {t: (depth_entries[t], confidence_entries[t], calibration_entries[t])
                              for t in depth_entries.keys() & confidence_entries.keys() & calibration_entries.keys()}
        self.entries = {t: rgb_entries[t] for t in rgb_entries.keys() & self.depth_entries.keys()}
        self.times = np.array(sorted(self.entries))
        if not len(self.times):
            raise ValueError("The sensor archives have no matching RGB, depth, confidence and calibration timestamps.")
        self.origin = float((folder / "rgb-time-origin.txt").read_text()) if rgb_name == sampled else min(rgb_entries)
        trajectory = np.loadtxt(folder / "lowres_wide.traj", ndmin=2)
        if trajectory.shape[1] != 7 or not np.all(np.isfinite(trajectory)) or not np.all(np.diff(trajectory[:, 0]) > 0):
            raise ValueError("Expected ordered ARKitScenes timestamp, rotation vector and translation rows.")
        self.poses = trajectory

    def match(self, frame, seconds):
        expected = self.origin + self.cut_start + seconds
        selected = self.times[(self.times >= expected - 0.8) & (self.times <= expected + 0.8)]
        scores = [(compare_rgb(frame, image(self.rgb, self.entries[t])), -abs(t - expected), float(t)) for t in selected]
        if not scores:
            return None
        score, _, timestamp = max(scores)
        return timestamp, expected, score

    def read(self, timestamp):
        pose_time = nearest(self.poses[:, 0], timestamp, 0.085)
        if pose_time is None:
            return None
        pose = self.poses[np.searchsorted(self.poses[:, 0], pose_time)]
        camera_to_world = self.camera_pose(pose)
        depth, camera = self.read_depth(timestamp)
        rgb = image(self.rgb, self.entries[timestamp])
        if rgb.shape[:2] != depth.shape:
            raise ValueError("Unexpected ARKitScenes RGB dimensions.")
        return depth, rgb, camera, camera_to_world, pose_time

    @staticmethod
    def camera_pose(pose):
        rotation = cv2.Rodrigues(pose[1:4])[0]
        camera_to_world = np.eye(4)
        camera_to_world[:3, :3] = rotation.T
        camera_to_world[:3, 3] = -rotation.T @ pose[4:7]
        return camera_to_world

    def read_depth(self, timestamp):
        depth_name, confidence_name, calibration_name = self.depth_entries[timestamp]
        width, height, fx, fy, cx, cy = map(float, self.calibration.read(calibration_name).split())
        camera = CameraIntrinsics(int(width), int(height), fx, fy, cx, cy)
        native_depth = image(self.depth, depth_name, cv2.IMREAD_UNCHANGED)
        confidence = image(self.confidence, confidence_name, cv2.IMREAD_UNCHANGED)
        if (native_depth.dtype != np.uint16 or native_depth.shape != confidence.shape
                or native_depth.shape != (camera.height, camera.width)
                or not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or min(fx, fy) <= 0):
            raise ValueError("Unexpected ARKitScenes depth, confidence or calibration format.")
        depth = native_depth.astype(np.float32) / 1000
        depth[(native_depth == 0) | (confidence < 2)] = np.nan
        return depth, camera


def comparison_values(predicted, sensor, mask):
    valid = (mask != 0) & np.isfinite(sensor) & np.isfinite(predicted) & (predicted > 0)
    if np.count_nonzero(valid) < 12:
        return None
    actual = float(np.median(sensor[valid]))
    estimate = float(np.median(predicted[valid]))
    return {"sensor_median_m": round(actual, 4), "estimated_median_m": round(estimate, 4),
            "absolute_error_m": round(abs(estimate - actual), 4), "common_pixels": int(np.count_nonzero(valid))}


def report_summary(rows):
    errors = {}
    for row in rows:
        for item in row.get("objects", ()):
            for name, comparison in item.get("depth_model_comparison", {}).items():
                if comparison:
                    errors.setdefault(name, []).append(comparison["absolute_error_m"])
    matched = [row for row in rows if row["status"] == "matched"]
    return {"sampled_frames": len(rows), "matched_frames": len(matched),
            "floor_supported_frames": sum(row["floor"] is not None for row in matched),
            "ceiling_supported_frames": sum(row["ceiling"] is not None for row in matched),
            "detected_instances": sum(len(row["objects"]) for row in matched),
            "instances_with_3d": sum(item["center_world_m"] is not None for row in matched for item in row["objects"]),
            "all_pairs": sum(len(row["relations"]) for row in matched),
            "pairs_with_3d": sum(pair["center_separation_m"] is not None for row in matched for pair in row["relations"]),
            "depth_comparison": {name: {"object_regions": len(values),
                                        "median_absolute_error_m": round(float(np.median(values)), 3),
                                        "p90_absolute_error_m": round(float(np.percentile(values, 90)), 3),
                                        "max_absolute_error_m": round(max(values), 3)}
                                 for name, values in errors.items()}}


def narration_observations(rows):
    """Expose the same geometry to a language model without pixels or dense masks."""
    keys = ("track_id", "world_id", "label", "score", "box_px", "geometry_status", "center_world_m", "center_view_m", "camera_range_m",
            "wearer_range_m", "azimuth_deg", "elevation_deg", "visible_extent_m", "visible_height_above_floor_m",
            "visible_top_below_ceiling_m", "valid_depth_fraction")
    for row in rows:
        if row["status"] == "matched":
            yield {"clip_seconds": row["clip_seconds"], "camera_world_m": row["world_camera_m"],
                   "coordinate_frame": "center_view_m is right, up, forward relative to camera lens, in meters",
                   "azimuth": "positive right and negative left, in degrees", "camera_motion": row["camera_motion"],
                   "floor": row["floor"],
                   "ceiling": row["ceiling"], "objects": [{key: obj[key] for key in keys} for obj in row["objects"]],
                   "relations": row["relations"]}


def write_points(path, clouds):
    points = np.concatenate([cloud[0] for cloud in clouds])
    colors = np.concatenate([cloud[1] for cloud in clouds])
    # Keep one sample per 3 cm cell so repeated frames do not flood the preview.
    _, index = np.unique(np.floor(points / 0.03).astype(np.int32), axis=0, return_index=True)
    header = ("ply\nformat ascii 1.0\ncomment ARKitScenes world coordinates in meters; positive z is up\n"
              f"element vertex {len(index)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("w", encoding="ascii") as output:
        output.write(header)
        np.savetxt(output, np.column_stack((points[index], colors[index])), fmt="%.4f %.4f %.4f %d %d %d")


def reference_clip(clip, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    entry = next((item for item in manifest["clips"] if item["file"] == clip.name), None)
    source = entry["source"] if entry is not None else {}
    if source.get("collection") != "ARKitScenes" or entry["orientation_correction_degrees_clockwise"]:
        raise ValueError("This reference adapter requires an unrotated ARKitScenes video in the forward-clips manifest.")
    if clip.parent != manifest_path.resolve().parent:
        raise ValueError("Choose the clip from the referenced manifest directory.")
    if (expected_hash := entry.get("sha256")) is not None:
        with clip.open("rb") as stream:
            actual_hash = sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                actual_hash.update(block)
        if actual_hash.hexdigest() != expected_hash:
            raise ValueError("The clip does not match the manifest's checksum.")
    return entry


def run(args):
    clip = args.clip.resolve()
    entry = reference_clip(clip, args.manifest)
    source = entry["source"]
    if args.wearer_offset is not None and not all(math.isfinite(value) for value in args.wearer_offset):
        raise ValueError("The wearer offset must contain three finite distances in meters.")
    args.output.mkdir(exist_ok=False, parents=True)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_OFFLINE", "True")
    detector = YoloDetector(args.weights, prompt_embeddings=args.prompt_embeddings)
    model_dirs = {"small": MODEL_DIRECTORY, "base": BASE_MODEL_DIRECTORY}
    models = {name: IndoorDepth(ROOT / "models" / model_dirs[name]) for name in dict.fromkeys(args.compare_depth)}
    rows, frames, clouds = [], [], []
    tracker = ObjectTracker()
    with ExitStack() as resources:
        reference = ArkitReference(args.reference / source["scan_id"], entry["source_start_seconds"], resources)
        cap = cv2.VideoCapture(str(clip))
        resources.callback(cap.release)
        if not cap.isOpened():
            raise ValueError("Could not open the clip.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The video has no usable frame rate.")
        for seconds in args.seconds:
            frame_index = round(seconds * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            row = {"video_frame": frame_index, "clip_seconds": round(frame_index / fps, 4), "status": "unmatched"}
            rows.append(row)
            if not ok:
                row["reason"] = "video_frame_unavailable"
                continue
            match = reference.match(frame, frame_index / fps)
            if match is None:
                row["reason"] = "no_reference_rgb_near_timestamp"
                continue
            timestamp, expected, score = match
            row["rgb_alignment"] = {"reference_timestamp_s": timestamp, "expected_timestamp_s": round(expected, 4),
                                    "time_offset_s": round(timestamp - expected, 4), "image_correlation": round(score, 4)}
            if score < 0.78:
                row["reason"] = "reference_image_did_not_match"
                continue
            measurement = reference.read(timestamp)
            if measurement is None:
                row["reason"] = "camera_pose_unavailable"
                continue
            depth, rgb, camera, pose, pose_time = measurement
            axes = viewer_axes(pose)
            origin = pose[:3, 3]
            world = project_depth(depth, camera, pose)
            tracked = tracker.update(detector.detect(frame), frame_index / fps)
            regions = [detection_region(item, (frame.shape[1], frame.shape[0]), depth.shape) for item in tracked]
            excluded = np.logical_or.reduce(regions) if regions else np.zeros(depth.shape, dtype=bool)
            floor = horizontal_surface(world, excluded, origin[2], "floor")
            ceiling = horizontal_surface(world, excluded, origin[2], "ceiling")
            predictions = {name: cv2.resize(model.predict(frame), (camera.width, camera.height), interpolation=cv2.INTER_AREA)
                           for name, model in models.items()}
            row.update(status="matched", pose_timestamp_s=pose_time, intrinsics=asdict(camera),
                       camera_to_world=pose.tolist(), world_camera_m=origin.tolist(), viewer_axes=axes.tolist(),
                       registered_depth_valid_fraction=round(float(np.isfinite(world[:, :, 2]).mean()), 4))
            frames.append((row, world, depth, origin, axes, tracked, regions, predictions, floor, ceiling))
            grid = world[::3, ::3]
            valid = np.isfinite(grid[:, :, 2])
            clouds.append((grid[valid], rgb[::3, ::3][valid][:, ::-1]))
            print(f"{clip.name} {seconds:g}s matched RGB at {timestamp:.3f} with correlation {score:.3f}", flush=True)

    floors = [frame[-2] for frame in frames]
    ceilings = [frame[-1] for frame in frames]
    association = WorldAssociations()
    previous = None
    for row, world, depth, origin, axes, tracked, regions, predictions, floor, ceiling in frames:
        floor = confirmed_surface(floor, floors)
        ceiling = confirmed_surface(ceiling, ceilings)
        objects, surfaces = [], {}
        for item, region in zip(tracked, regions):
            obj, surface = describe_object(item, region, depth, world, origin, axes, floor, ceiling, args.wearer_offset)
            if surface is not None:
                surfaces[len(objects)] = surface
                obj["depth_model_comparison"] = {name: comparison_values(estimate, depth, region)
                                                   for name, estimate in predictions.items()}
            objects.append(obj)
        association.update(objects)
        row.update(floor=floor, ceiling=ceiling, objects=objects, relations=describe_pairs(objects, surfaces),
                   camera_motion=describe_camera_motion(previous, row) if previous is not None else None)
        previous = row

    summary = report_summary(rows)
    summary.update(clip=clip.name, scan=source["scan_id"], detector=args.weights.name,
                   detector_labels=detector.model.names, depth_source="ARKitScenes low-resolution LiDAR, high-confidence pixels",
                   prompt_embeddings=args.prompt_embeddings.name if args.prompt_embeddings else None,
                   viewer_axes="meters: right, gravity up, horizontal forward; origin at camera lens",
                   world_axes="ARKitScenes world coordinates in meters; +Z up",
                   wearer_offset_view_m=args.wearer_offset,
                   camera_color_alignment="per-sample RGB correlation with minimum 0.78",
                   reobserved_world_landmarks=sum(item["observations"] > 1 for item in association.landmarks()))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (args.output / "spatial-events.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    if not frames:
        raise ValueError("No frames matched a usable RGB-D reference. See spatial-events.jsonl.")
    if any(len(cloud[0]) for cloud in clouds):
        write_points(args.output / "visible-world.ply", clouds)
    (args.output / "world-landmarks.json").write_text(json.dumps(association.landmarks(), indent=2) + "\n", encoding="utf-8")
    with (args.output / "narration-facts.jsonl").open("w", encoding="utf-8") as stream:
        for row in narration_observations(rows):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(report_summary(rows), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path, required=True, help="Directory of downloaded per-scan ARKitScenes folders")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "yoloe-26s-seg.pt")
    parser.add_argument("--prompt-embeddings", type=Path, help="Prepared YOLOE prompt embeddings for this replay")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the report and point cloud")
    parser.add_argument("--seconds", nargs="+", type=float, default=SAMPLES)
    parser.add_argument("--compare-depth", choices=("small", "base"), action="append", default=[])
    parser.add_argument("--wearer-offset", nargs=3, type=float, metavar=("RIGHT", "UP", "FORWARD"),
                        help="Measured wearer reference point offset in meters in the gravity-aligned camera frame")
    args = parser.parse_args()
    if any(not math.isfinite(time) or time < 0 for time in args.seconds) or sorted(set(args.seconds)) != list(args.seconds):
        parser.error("Sample seconds must be nonnegative, unique and increasing.")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Drishti spatial replay: {exc}\n")


if __name__ == "__main__":
    main()
