import argparse
from contextlib import ExitStack
from dataclasses import asdict
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from .depth import MODEL_DIRECTORY, IndoorDepth, estimate_object_depth
from .narration import DIRECTION_REFERENCES, Narrator, sector
from .perception import PeopleDetector, YoloDetector
from .scene_context import CameraIntrinsics, SceneObject, build_scene, vertical_sector
from .tracking import CameraTranslation, ObjectTracker
from .view_motion import MotionLandmarks


ROOT = Path(__file__).resolve().parents[1]
CAPTION_DURATION = 1.8


def demo_frames():
    spec = find_spec("ultralytics")
    if spec is None:
        raise ValueError("The photo demo requires ultralytics. Supply a video file instead.")
    photo = cv2.imread(str(Path(spec.origin).parent / "assets" / "bus.jpg"))
    if photo is None:
        raise ValueError("The Ultralytics demo photo is unavailable. Supply a video file.")
    height, width = photo.shape[:2]
    photo = cv2.resize(photo, (int(width * 540 / height), 540))
    # A pan over one photograph exercises replay. It cannot establish real object motion.
    for i in range(30):
        offset = round(60 * i / 29)
        yield photo[:, offset:offset + 320].copy()


def video_frames(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def timestamp(seconds):
    minutes, millis = divmod(round(seconds * 1000), 60000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{millis // 1000:02},{millis % 1000:03}"


def write_caption(stream, caption, end):
    number, start, phrase = caption
    end = min(end, start + CAPTION_DURATION)
    stream.write(f"{number}\n{timestamp(start)} --> {timestamp(end)}\n{phrase}\n\n")


def depth_text(estimate):
    if estimate is None:
        return ""
    meters = estimate["meters"]
    return ", depth unknown" if meters is None else f", depth ~{meters:.1f} m"


def run(args):
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_OFFLINE", "True")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    weights = args.weights or ROOT / "models" / "yolo11n.pt"
    if args.weights and not weights.is_file():
        raise ValueError(f"Missing local detector weights: {weights}")
    if args.people_only or not weights.is_file():
        detector = PeopleDetector()
    else:
        detector = YoloDetector(weights, prompt_embeddings=args.prompt_embeddings, image_size=args.image_size)
    depth_path = args.depth_model or ROOT / "models" / MODEL_DIRECTORY
    depth_model = IndoorDepth(depth_path) if args.depth or args.depth_model else None
    speaker = None
    if args.speak:
        from win32com.client import Dispatch
        speaker = Dispatch("SAPI.SpVoice")

    with ExitStack() as resources:
        if args.demo:
            fps, frames, source = 10.0, demo_frames(), "demo: pan over Ultralytics bus.jpg"
        else:
            if not args.video.is_file():
                raise ValueError(f"Video file does not exist: {args.video}")
            capture = cv2.VideoCapture(str(args.video))
            resources.callback(capture.release)
            if not capture.isOpened():
                raise ValueError("OpenCV could not open the video.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Video has no usable frame rate. Export a constant frame rate clip.")
            frames, source = video_frames(capture), args.video.name

        args.output.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="replay-", dir=args.output))
        print(f"{detector.name} | {folder.resolve()}", flush=True)
        events = resources.enter_context((folder / "events.jsonl").open("w", encoding="utf-8"))
        subtitles = resources.enter_context((folder / "observations.srt").open("w", encoding="utf-8"))
        scenes = (resources.enter_context((folder / "scene-context.jsonl").open("w", encoding="utf-8"))
                  if args.scene_context else None)
        writer = None
        camera_translation = CameraTranslation()
        motion_landmarks = MotionLandmarks()
        tracker = ObjectTracker()
        narrator = Narrator(args.direction_reference)
        detections = []
        depth_by_track = {}
        frame_count = message_count = 0
        stride = max(1, round(fps * args.sample_period))
        pending_caption = None
        for index, frame in enumerate(frames):
            seconds = index / fps
            height, width = frame.shape[:2]
            frame_offset = camera_translation.update(frame, seconds=seconds)
            if writer is None:
                size = (width - width % 2, height - height % 2)
                writer = cv2.VideoWriter(str(folder / "review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                resources.callback(writer.release)
                if not writer.isOpened():
                    raise ValueError("The OpenCV build could not create an MP4 output.")
            if index % stride == 0:
                detections = tracker.update(detector.detect(frame), seconds, frame_offset)
                motion = camera_translation.motion
                focus = motion_landmarks.update(detections, width, height, seconds, motion)
                motion_evidence = {**asdict(motion), "focus_track_id": focus} if motion is not None else None
                depth_by_track = {}
                if depth_model and detections:
                    depth_map = depth_model.predict(frame)
                    depth_by_track = {
                        d.track_id: asdict(estimate_object_depth(depth_map, d, depth_model.max_depth))
                        for d in detections
                    }
                announcement = narrator.update(detections, width, seconds, tracker.active_ids)
                message = announcement.message if announcement else None
                detected_objects = [dict(**asdict(d), sector=sector(d.box, width)) for d in detections]
                if depth_model:
                    for obj in detected_objects:
                        obj["depth"] = depth_by_track[obj["track_id"]]
                record = dict(frame=index, seconds=round(seconds, 3), message=message,
                              announced_track_id=announcement.track_id if announcement else None,
                              announcement=asdict(announcement) if announcement else None,
                              image_shift_px=list(frame_offset),
                              view_motion=motion_evidence,
                              detections=detected_objects)
                events.write(json.dumps(record) + "\n")
                if scenes is not None:
                    observations = [SceneObject(obj["track_id"], obj["label"], obj["box"], obj["sector"],
                                                vertical_sector(obj["box"], height), obj["depth"]["meters"],
                                                obj["depth"]["spread_m"], obj["score"]) for obj in detected_objects]
                    scene = build_scene(round(seconds, 3), width, height, observations, args.camera_calibration)
                    scenes.write(json.dumps({"frame": index, **scene.as_dict(), "view_motion": motion_evidence},
                                            allow_nan=False) + "\n")
                objects = ", ".join(
                    f"{obj['label']} #{obj['track_id']} ({obj['sector']}, score {obj['score']:.2f}"
                    f"{depth_text(obj.get('depth'))})"
                    for obj in detected_objects
                )
                print(f"{seconds:7.2f}s  Detected: {objects or 'none'}", flush=True)
                if message:
                    print(f"{seconds:7.2f}s  Narration: {message}", flush=True)
                    if speaker:
                        speaker.Speak(message)
                    if pending_caption:
                        write_caption(subtitles, pending_caption, seconds)
                    message_count += 1
                    pending_caption = (message_count, seconds, message)
            for d in detections:
                x1, y1, x2, y2 = d.box
                cv2.rectangle(frame, (x1,y1), (x2,y2), (60,210,255), 2)
                if d.mask_polygon:
                    cv2.polylines(frame, [np.asarray(d.mask_polygon, dtype=np.int32)], True, (80,220,100), 2)
                label = f"{d.label} #{d.track_id}{depth_text(depth_by_track.get(d.track_id))}"
                (label_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                label_x = max(0, min(x1, width - label_width - 2))
                cv2.putText(frame, label, (label_x, max(18,y1)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (60,210,255), 2)
            if pending_caption:
                _, start, phrase = pending_caption
                cv2.rectangle(frame, (0,height-34), (width,height), (25,25,25), -1)
                cv2.putText(frame, phrase, (6,height-10), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,255,255), 1)
                if (index + 1) / fps >= start + CAPTION_DURATION:
                    write_caption(subtitles, pending_caption, (index + 1) / fps)
                    pending_caption = None
            writer.write(frame[:size[1], :size[0]])
            frame_count += 1
        if not frame_count:
            raise ValueError("The clip contains no decodable frames.")
        if pending_caption:
            write_caption(subtitles, pending_caption, frame_count / fps)
    summary = dict(source=source, detector=detector.name, frames=frame_count, fps=fps, width=width, height=height,
                   sample_stride=stride, messages=message_count,
                   narration_policy="furniture-priority-per-track", tracker="camera-adjusted-motion-assignment",
                   direction_reference=args.direction_reference)
    if isinstance(detector, YoloDetector):
        summary["weights"] = weights.name
        if args.prompt_embeddings:
            summary["prompt_profile"] = args.prompt_embeddings.name
    if depth_model:
        summary["depth_model"] = depth_path.name
        summary["depth_reference"] = "optical-axis-meters"
    if scenes is not None:
        summary["scene_context"] = "scene-context.jsonl"
        if args.camera_calibration is not None:
            summary["camera_intrinsics"] = asdict(args.camera_calibration)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {frame_count} frames and {message_count} observations.")


def main():
    parser = argparse.ArgumentParser(description="Replay a local constant frame rate video with Drishti.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Pan over a packaged example photograph")
    source.add_argument("--video", type=Path, help="Recorded walking video")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--people-only", action="store_true", help="Use OpenCV's built-in person detector")
    model.add_argument("--weights", type=Path, help="Trusted local Ultralytics detection weights")
    parser.add_argument("--prompt-embeddings", type=Path, help="Prepared text prompts for a local YOLOE checkpoint")
    parser.add_argument("--image-size", type=int, help="Detector input size in pixels")
    parser.add_argument("--sample-period", type=float, default=0.2, help="Time between samples in seconds")
    parser.add_argument("--speak", action="store_true", help="Read observations aloud during processing (Windows)")
    parser.add_argument("--direction-reference", choices=DIRECTION_REFERENCES, default="camera",
                        help="Camera-relative phrases (default), forward-facing torso mount, or object names only")
    parser.add_argument("--depth", action="store_true", help="Estimate indoor depth in meters for replay review")
    parser.add_argument("--depth-model", type=Path, help="Use an alternate local metric-depth model directory")
    parser.add_argument("--scene-context", action="store_true", help="Export object geometry and relationships for all analysis samples")
    parser.add_argument("--camera-calibration", type=Path, help="Recorded camera intrinsics JSON for 3D estimates")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if args.prompt_embeddings and not args.weights:
        parser.error("--prompt-embeddings requires --weights with a text-prompted YOLOE checkpoint.")
    if not math.isfinite(args.sample_period) or args.sample_period <= 0:
        parser.error("--sample-period must be positive and finite.")
    if args.image_size is not None and args.image_size < 32:
        parser.error("--image-size must be at least 32 pixels.")
    try:
        if args.camera_calibration:
            args.camera_calibration = CameraIntrinsics.read(args.camera_calibration)
            args.scene_context = True
        if args.scene_context:
            args.depth = True
        run(args)
    except (ValueError, OSError, ImportError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Drishti: {error}\n")


if __name__ == "__main__":
    main()
