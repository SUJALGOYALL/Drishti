"""Reconstruct measured indoor surfaces and score them against withheld LiDAR frames."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .indoor_motion import compare_motion, intrinsic_matrix, reobserved_objects
from .spatial_replay import ArkitReference, DEFAULT_MANIFEST, nearest, reference_clip


VOXEL_M = 0.025
TRUNCATION_M = 0.075
DEPTH_LIMIT_M = 6.0
HOLDOUT_TOLERANCE_M = 0.10


class PoseTimeline:
    def __init__(self, reference):
        self.times = reference.poses[:, 0]
        self.transforms = np.array([reference.camera_pose(row) for row in reference.poses])
        self.rotations = Slerp(self.times, Rotation.from_matrix(self.transforms[:, :3, :3]))

    def at(self, timestamp):
        index = int(np.searchsorted(self.times, timestamp))
        if index < len(self.times) and self.times[index] == timestamp:
            return self.transforms[index]
        if not 0 < index < len(self.times):
            return None
        start, end = self.times[index - 1:index + 1]
        if end - start > 0.18:
            return None
        fraction = (timestamp - start) / (end - start)
        pose = np.eye(4)
        pose[:3, :3] = self.rotations([timestamp]).as_matrix()[0]
        pose[:3, 3] = (1 - fraction) * self.transforms[index - 1, :3, 3] + fraction * self.transforms[index, :3, 3]
        return pose


def clean_depth(depth):
    measured = np.isfinite(depth) & (depth >= 0.15) & (depth <= DEPTH_LIMIT_M)
    jumps = np.zeros_like(measured)
    for first, second in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        gap = np.abs(depth[first] - depth[second])
        edge = measured[first] & measured[second] & (gap > 0.12 + 0.04 * np.minimum(depth[first], depth[second]))
        jumps[first] |= edge
        jumps[second] |= edge
    return np.where(measured & ~jumps, depth, 0).astype(np.float32)


def corroborated_depth(depth, camera, pose, neighbors):
    """Keep pixels corroborated by another fused view, using no held-out depth."""
    y, x = np.nonzero(depth > 0)
    z = depth[y, x]
    local = np.column_stack(((x - camera.cx) * z / camera.fx, (y - camera.cy) * z / camera.fy, z))
    world = local @ pose[:3, :3].T + pose[:3, 3]
    supported = np.zeros(len(z), dtype=bool)
    for observed, intrinsics, target_pose in neighbors:
        target = (world - target_pose[:3, 3]) @ target_pose[:3, :3]
        optical_depth = target[:, 2]
        xy = np.rint(target[:, :2] / np.maximum(optical_depth[:, None], 0.15)
                     * (intrinsics.fx, intrinsics.fy) + (intrinsics.cx, intrinsics.cy)).astype(int)
        cols, rows = xy.T
        inside = np.flatnonzero((optical_depth > 0.15) & (cols >= 0) & (cols < intrinsics.width)
                                & (rows >= 0) & (rows < intrinsics.height))
        observed_z = observed[rows[inside], cols[inside]]
        projected_z = optical_depth[inside]
        supported[inside] |= (observed_z > 0) & (np.abs(observed_z - projected_z) <= 0.045 + 0.02 * projected_z)
    filtered = np.zeros_like(depth)
    filtered[y[supported], x[supported]] = z[supported]
    return filtered


def fuse_frame(o3d, volume, depth, rgb, camera, pose):
    depth_image = o3d.t.geometry.Image(np.rint(1000 * depth).astype(np.uint16))
    color_image = o3d.t.geometry.Image(rgb)
    intrinsics = o3d.core.Tensor(intrinsic_matrix(camera))
    world_to_camera = o3d.core.Tensor(np.linalg.inv(pose))
    trunc_voxels = TRUNCATION_M / VOXEL_M
    blocks = volume.compute_unique_block_coordinates(
        depth_image, intrinsics, world_to_camera, 1000.0, DEPTH_LIMIT_M, trunc_voxels
    )
    volume.integrate(blocks, depth_image, color_image, intrinsics, world_to_camera,
                     1000.0, DEPTH_LIMIT_M, trunc_voxels)


def holdout_stats(o3d, mesh, held):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    rows, differences = [], []
    for clip_seconds, depth, camera, pose in held:
        y, x = np.indices(depth.shape)
        keep = (depth > 0) & (x % 3 == 0) & (y % 3 == 0)
        measured = depth[keep]
        if not len(measured):
            continue
        camera_rays = np.column_stack(((x[keep] - camera.cx) / camera.fx,
                                       (y[keep] - camera.cy) / camera.fy, np.ones(len(measured))))
        directions = camera_rays @ pose[:3, :3].T
        rays = np.column_stack((np.broadcast_to(pose[:3, 3], directions.shape), directions)).astype(np.float32)
        hits = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        good = np.isfinite(hits)
        error = np.abs(hits[good] - measured[good])
        differences.append(error)
        rows.append({"clip_seconds": clip_seconds, "lidar_rays": len(measured), "mesh_hits": len(error),
                     "within_10cm": int(np.count_nonzero(error <= HOLDOUT_TOLERANCE_M)),
                     "median_absolute_error_m_on_hits": float(np.median(error)) if len(error) else None})
    count = sum(row["lidar_rays"] for row in rows)
    if not count:
        raise ValueError("Held-out LiDAR frames contain no usable evaluation rays.")
    errors = np.concatenate(differences)
    return {"heldout_frames": len(rows), "lidar_rays": count, "mesh_hits": len(errors),
            "mesh_hit_fraction": float(len(errors) / count),
            "within_10cm_fraction_of_all_lidar_rays": float(np.count_nonzero(errors <= HOLDOUT_TOLERANCE_M) / count),
            "median_absolute_error_m_on_hits": float(np.median(errors)) if len(errors) else None,
            "p90_absolute_error_m_on_hits": float(np.quantile(errors, 0.90)) if len(errors) else None,
            "per_frame": rows}


def stationary_planes(o3d, mesh, held):
    """Find large surfaces and check whether independently withheld observations agree."""
    vertices = np.asarray(mesh.vertices)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(vertices)).voxel_down_sample(0.05)
    observed = []
    for _, depth, camera, pose in held:
        y, x = np.indices(depth.shape)
        keep = (depth > 0) & (x % 4 == 0) & (y % 4 == 0)
        z = depth[keep]
        local = np.column_stack(((x[keep] - camera.cx) * z / camera.fx,
                                 (y[keep] - camera.cy) * z / camera.fy, z))
        observed.append(local @ pose[:3, :3].T + pose[:3, 3])
    measured = np.concatenate(observed)
    planes = []
    o3d.utility.random.seed(42)
    for _ in range(6):
        if len(cloud.points) < 150:
            break
        coefficients, indexes = cloud.segment_plane(distance_threshold=0.045, ransac_n=3, num_iterations=350)
        if len(indexes) < 150:
            break
        normal = coefficients[:3]
        offset = coefficients[3]
        inliers = np.asarray(cloud.points)[indexes]
        low, high = inliers.min(axis=0), inliers.max(axis=0)
        cloud = cloud.select_by_index(indexes, invert=True)
        if np.ptp(inliers, axis=0).max() < 0.8:
            continue
        region = measured[np.all((measured >= low - 0.05) & (measured <= high + 0.05), axis=1)]
        errors = np.abs(region @ normal + offset)
        height = abs(normal[2])
        planes.append({"kind": "horizontal_candidate" if height > 0.95 else
                       "vertical_candidate" if height < 0.18 else "inclined_candidate",
                       "equation_abcd": coefficients.tolist(), "aabb_world_min_m": low.tolist(),
                       "aabb_world_max_m": high.tolist(), "fit_voxels": len(indexes),
                       "heldout_points_in_bounds": len(region),
                       "heldout_points_within_5cm": int(np.count_nonzero(errors <= 0.05))})
    return planes


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    try:
        import open3d as o3d
    except ImportError as error:
        raise RuntimeError("Install requirements-reconstruction.txt to run the indoor mesh replay.") from error

    clip = args.clip.resolve()
    entry = reference_clip(clip, args.manifest)
    anchors = [json.loads(line) for line in args.sparse_run.joinpath("spatial-events.jsonl").read_text(encoding="utf-8").splitlines()]
    anchors = [row for row in anchors if row["status"] == "matched"]
    anchor_seconds = [row["clip_seconds"] for row in anchors]
    if not anchors or read_summary(args.sparse_run)["clip"] != clip.name:
        raise ValueError("The sparse comparison must be a successful spatial replay of this same clip.")
    if any(row["rgb_alignment"]["image_correlation"] < 0.78 or
           abs(row["rgb_alignment"]["time_offset_s"]) > 0.025 for row in anchors):
        raise ValueError("Clip-to-sensor timing is outside the 25 ms alignment tolerance.")

    duration = entry["source_end_seconds"] - entry["source_start_seconds"]
    if not math.isfinite(args.start_at) or not 0 <= args.start_at < duration:
        raise ValueError("--start-at must be in the clip time range.")
    args.output.mkdir(exist_ok=False, parents=True)
    volumes = {name: o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3d.core.float32,) * 3,
        attr_channels=((1,), (1,), (3,)), voxel_size=VOXEL_M, block_resolution=16, block_count=1000
    ) for name in ("sparse", "dense")}
    held = []
    frames = []
    motion = []
    dense_inputs = {}
    previous = None
    with ExitStack() as resources:
        reference = ArkitReference(args.reference / entry["source"]["scan_id"], entry["source_start_seconds"], resources)
        start = reference.origin + reference.cut_start
        if any(abs(row["rgb_alignment"]["reference_timestamp_s"] - start - row["clip_seconds"]) > 0.025
               for row in anchors):
            raise ValueError("The sparse comparison uses a different sensor clock or cut.")
        timeline = PoseTimeline(reference)
        depth_times = np.array(sorted(reference.depth_entries))
        capture = cv2.VideoCapture(str(clip))
        resources.callback(capture.release)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps < 8:
            raise ValueError("The clip must decode at 8 frames/s or faster.")
        cadence = round(fps / 8)
        spacing = round(fps / cadence)
        sparse_frames = {round(seconds * fps) for seconds in anchor_seconds}
        fused_counts = {name: 0 for name in volumes}
        anchor_by_frame = {round(row["clip_seconds"] * fps): row for row in anchors}
        for index in range(math.ceil(duration * fps)):
            if not capture.grab():
                break
            scheduled = index % cadence == 0
            if not scheduled and index not in sparse_frames:
                continue
            seconds = index / fps
            test = scheduled and (index // cadence) % spacing == spacing // 2 and index not in sparse_frames
            expected = start + seconds
            anchor = anchor_by_frame.get(index)
            timestamp = anchor["rgb_alignment"]["reference_timestamp_s"] if anchor else nearest(depth_times, expected, 0.025)
            pose = timeline.at(timestamp) if timestamp is not None else None
            record = {"frame": index, "clip_seconds": seconds, "status": "unavailable", "sensor_timestamp_s": timestamp}
            frames.append(record)
            if pose is None:
                continue
            depth, camera = reference.read_depth(timestamp)
            depth = clean_depth(depth)
            if not np.any(depth):
                continue
            eligible = seconds >= args.start_at
            record.update(status="heldout" if test else "fused", intrinsics=asdict(camera),
                          camera_to_world=pose.tolist(), world_camera_m=pose[:3, 3].tolist(),
                          sensor_minus_clip_time_s=timestamp - expected,
                          valid_depth_pixels=int(np.count_nonzero(depth)), integrated_into=[])
            ok, bgr = capture.retrieve()
            if not ok:
                raise ValueError(f"Could not read color at clip time {seconds:g}.")
            rgb = cv2.cvtColor(cv2.resize(bgr, (camera.width, camera.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            current = (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), depth, camera, pose, seconds)
            if previous is not None and seconds - previous[-1] <= 0.3:
                motion.append(compare_motion(previous, current))
            previous = current
            if not eligible:
                record["status"] = "excluded_before_mapping_interval"
                continue
            if test:
                held.append((seconds, depth, camera, pose))
                continue
            dense_inputs[index] = (depth, camera, pose, rgb, record)
            if index in sparse_frames:
                fuse_frame(o3d, volumes["sparse"], depth, rgb, camera, pose)
                fused_counts["sparse"] += 1
                record["integrated_into"].append("sparse")

        frame_numbers = np.array(sorted(dense_inputs))
        for index, (depth, camera, pose, rgb, record) in dense_inputs.items():
            neighbors = []
            neighbor_frames = []
            for offset in (-3, -2, 2, 3):
                number = nearest(frame_numbers, index + offset * cadence, cadence / 2)
                if number is not None:
                    neighbors.append(dense_inputs[number][:3])
                    neighbor_frames.append(int(number))
            filtered = corroborated_depth(depth, camera, pose, neighbors)
            record["dense_corroborated_depth_pixels"] = int(np.count_nonzero(filtered))
            record["dense_corroboration_frames"] = neighbor_frames
            if not record["dense_corroborated_depth_pixels"]:
                continue
            fuse_frame(o3d, volumes["dense"], filtered, rgb, camera, pose)
            fused_counts["dense"] += 1
            record["integrated_into"].append("dense")
            if fused_counts["dense"] % 40 == 0:
                print(f'Fused {fused_counts["dense"]} corroborated depth frames.', flush=True)

        trajectory = [{"clip_seconds": float(timestamp - start), "sensor_timestamp_s": float(timestamp),
                       "camera_to_world": pose.tolist(), "world_camera_m": pose[:3, 3].tolist(),
                       "in_mapping_interval": bool(timestamp - start >= args.start_at)}
                      for timestamp, pose in zip(timeline.times, timeline.transforms)
                      if start <= timestamp < start + duration]

    if not held or min(fused_counts.values()) == 0:
        raise ValueError("Need usable training and held-out depth frames for both meshes.")
    for filename, items in (("frames.jsonl", frames), ("camera-trajectory.jsonl", trajectory),
                            ("camera-motion-checks.jsonl", motion)):
        with (args.output / filename).open("w", encoding="utf-8") as output:
            for row in items:
                output.write(json.dumps(row, allow_nan=False) + "\n")
    dump_json(args.output / "static-object-checks.json", reobserved_objects(anchors))
    successful = [row for row in motion if row["status"] == "compared"]
    summary = {"clip": clip.name, "scan": entry["source"]["scan_id"], "fusion": "Open3D RGB-D TSDF",
               "world_axes": "ARKitScenes world XYZ in meters, +Z up",
               "camera_axes": "Optical XYZ in meters, +X right, +Y down, +Z forward",
               "depth_source": "ARKitScenes high-confidence LiDAR, filtered at depth discontinuities",
               "color_source": "Local replay RGB aligned using the sensor clock and sparse correlation checks",
               "voxel_m": VOXEL_M, "truncation_m": TRUNCATION_M, "depth_limit_m": DEPTH_LIMIT_M,
               "dense_corroboration": {
                   "sample_offsets": [-3, -2, 2, 3], "sample_stride_video_frames": cadence,
                   "required_neighbor_count": 1, "depth_difference_limit_m": "0.045 + 0.02 * projected_depth_m",
               },
               "mapping_start_clip_seconds": args.start_at,
               "trajectory_poses": len(trajectory), "poses_in_mapping_interval": sum(
                   item["in_mapping_interval"] for item in trajectory), "pose_source": "ARKit trajectory, interpolated at the depth timestamp",
               "rgb_anchor_checks": len(anchors), "rgb_anchor_max_abs_offset_s": max(
                   abs(row["rgb_alignment"]["time_offset_s"]) for row in anchors), "models": {}}
    summary["relative_pose_check"] = {
        "method": "Forward-backward optical feature tracks, LiDAR 3D anchors, and robust PnP compared with recorded ARKit poses.",
        "attempted": len(motion), "compared": len(successful),
    }
    for field in ("translation_error_m", "rotation_error_deg"):
        values = [row[field] for row in successful]
        for label, quantile in (("median", 0.5), ("p90", 0.9), ("max", 1.0)):
            summary["relative_pose_check"][f"{label}_{field}"] = float(np.quantile(values, quantile)) if values else None
    for name, volume in volumes.items():
        weight_threshold = 4.5 if name == "dense" else 0.5
        mesh = volume.extract_triangle_mesh(weight_threshold=weight_threshold).to_legacy()
        if mesh.is_empty():
            raise ValueError(f"No triangles were recovered for the {name} mesh.")
        mesh.compute_vertex_normals()
        colors = np.asarray(mesh.vertex_colors)
        np.clip(colors, 0, 1, out=colors)
        if not o3d.io.write_triangle_mesh(str(args.output / f"mesh-{name}.ply"), mesh):
            raise OSError(f"Could not write the {name} mesh.")
        stats = holdout_stats(o3d, mesh, held)
        summary["models"][name] = {"fused_frames": fused_counts[name], "vertices": len(mesh.vertices),
                                   "triangles": len(mesh.triangles), "mesh_extraction_weight_threshold": weight_threshold,
                                   "holdout": stats}
        print(name, fused_counts[name], len(mesh.vertices), stats["within_10cm_fraction_of_all_lidar_rays"], flush=True)
        if name == "dense":
            dump_json(args.output / "static-planes.json", stationary_planes(o3d, mesh, held))
    dump_json(args.output / "summary.json", summary)


def read_summary(run_path):
    return json.loads((run_path / "summary.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--sparse-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-at", type=float, default=0.0,
                        help="Start mapping at a verified clip time. Earlier camera observations stay in the logs.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
