import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
from os import environ
from pathlib import Path
from time import monotonic, sleep

from prototype.narration import DIRECTION_REFERENCES
from prototype.live_scene import build_live_scene
from prototype.scene_context import CameraIntrinsics
from .session import ROOT, STALE_AFTER, Session
from .speech import RecentSpeech, Speech


def headless(args, source):
    session = Session(source, direction=args.direction_reference, depth=args.depth, weights=args.weights,
                      depth_speech=args.speak_estimated_depth, realtime_review=args.real_time,
                      depth_model=args.depth_model, live_narration=args.live_narration,
                      live_geometry=args.live_geometry)
    voice = Speech() if args.speak else None
    recent = (RecentSpeech(voice, STALE_AFTER, interrupt_priority=not (session.depth_speech or session.live_narration))
              if voice and session.continuous_preview else None)
    if voice and voice.error:
        print(voice.error, flush=True)
    rows = args.log.open("x", encoding="utf-8") if args.log else nullcontext()
    last_sample = -1
    last_geometry = -1
    last_state = None
    voice_error = voice.error if voice else None
    with rows as stream:
        session.start()
        started = monotonic()
        try:
            while True:
                snapshot = session.snapshot()
                if snapshot.state != last_state:
                    last_state = snapshot.state
                    print(snapshot.detail, flush=True)
                    if stream:
                        stream.write(json.dumps({"type": "status", "state": last_state,
                                                 "detail": snapshot.detail}) + "\n")
                    if voice and snapshot.state in ("limited", "stale", "error"):
                        if recent:
                            recent.clear()
                        voice.say(snapshot.detail)
                if snapshot.sample != last_sample and snapshot.state in ("active", "ended") and snapshot.frame is not None:
                    last_sample = snapshot.sample
                    if snapshot.message:
                        print(f"{snapshot.seconds:.2f}s  {snapshot.message}", flush=True)
                        if voice and recent is None:
                            voice.say(snapshot.message)
                    if stream:
                        stream.write(json.dumps({
                            "type": "frame",
                            "seconds": round(snapshot.seconds, 3),
                            "processing_ms": round(snapshot.processing_ms, 1),
                            "frame_age_ms": round((monotonic() - snapshot.captured_at) * 1000, 1),
                            "object_count": len(snapshot.objects),
                            "message": snapshot.message,
                            "message_track_ids": snapshot.message_track_ids,
                            "view_motion": ({**asdict(snapshot.view_motion), "focus_track_id": snapshot.motion_focus}
                                            if snapshot.view_motion is not None else None),
                        }) + "\n")
                if recent and snapshot.state in ("active", "ended"):
                    narration = session.take_narration()
                    if narration:
                        recent.offer(narration.message, narration.captured_at, narration.message_priority)
                    recent.tick()
                    if session.depth_speech or session.live_narration:
                        session.set_speech_ready(recent.pending is None and voice.is_idle())
                if session.live_geometry and snapshot.state == "active":
                    geometry, _ = session.live_depth()
                    if geometry is not None and geometry.sample != last_geometry:
                        last_geometry = geometry.sample
                        scene = build_live_scene(geometry, args.camera_calibration, args.wearer_offset)
                        print(f"{geometry.seconds:.2f}s  Geometry: {sum(obj['camera_xyz_m'] is not None for obj in scene['objects'])}"
                              f" / {len(scene['objects'])} objects with estimated 3D.", flush=True)
                        if stream:
                            stream.write(json.dumps({"type": "live_geometry", "scene": scene,
                                                     "detector_weights": session.weights.name,
                                                     "prompt_profile": session.prompt_embeddings.name if session.prompt_embeddings else None,
                                                     "depth_model": session.depth_model.name,
                                                     "frame_age_ms": (monotonic() - geometry.captured_at) * 1000}) + "\n")
                if voice and voice.error != voice_error:
                    voice_error = voice.error
                    print(voice_error, flush=True)
                if snapshot.state in ("error", "ended", "stopped"):
                    if snapshot.state == "ended" and recent:
                        if recent.pending is not None:
                            sleep(0.05)
                            continue
                        voice.wait(3000)
                    if voice and snapshot.state == "error":
                        voice.wait(3000)
                    return int(snapshot.state == "error")
                if args.duration is not None and monotonic() - started >= args.duration:
                    print("Time limit reached.", flush=True)
                    return int(last_sample < 0)
                sleep(0.05)
        except KeyboardInterrupt:
            print("Stopped.", flush=True)
            return 0
        finally:
            session.stop()
            if voice:
                voice.stop()


def main():
    parser = argparse.ArgumentParser(description="Drishti desktop camera and recorded-video review.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--camera", type=int, help="Local camera index (default: 0)")
    sources.add_argument("--video", type=Path, help="Local constant-frame-rate video")
    parser.add_argument("--headless", action="store_true", help="Run without a window")
    parser.add_argument("--speak", action="store_true", help="Enable Windows speech at startup")
    parser.add_argument("--live-narration", action="store_true", help="Start the camera with spoken object descriptions")
    parser.add_argument("--live-geometry", action="store_true", help="Show experimental webcam geometry and live narration")
    parser.add_argument("--depth", action="store_true", help="Show experimental depth in video review")
    parser.add_argument("--depth-model", type=Path, help="Use an alternate local indoor metric-depth model directory")
    parser.add_argument("--speak-estimated-depth", action="store_true",
                        help="Speak experimental camera positions and estimated depths during video review")
    parser.add_argument("--real-time", action="store_true", help="Keep video playback moving during analysis and speech")
    parser.add_argument("--ai-scene", action="store_true", help="Speak periodic AI scene summaries for recorded video")
    parser.add_argument("--camera-calibration", type=Path, help="Camera intrinsics JSON for 3D estimates")
    parser.add_argument("--wearer-offset", nargs=3, type=float, metavar=("RIGHT", "UP", "FORWARD"),
                        help="Measured lens-to-wearer offset in meters in the camera axes")
    parser.add_argument("--direction-reference", choices=DIRECTION_REFERENCES)
    parser.add_argument("--weights", type=Path, help="Trusted local YOLO detection checkpoint")
    parser.add_argument("--log", type=Path, help="Save a new timing log in headless mode")
    parser.add_argument("--duration", type=float, help="Stop a headless run after this many wall-clock seconds")
    args = parser.parse_args()
    if args.live_geometry:
        args.live_narration = True
    if args.live_narration:
        if args.video is not None or args.depth or args.speak_estimated_depth or args.ai_scene:
            parser.error("--live-narration uses the webcam and describes visible objects and their image positions.")
        args.speak = True
    if args.direction_reference is None:
        args.direction_reference = "camera" if args.live_narration else "none"
    if args.ai_scene or (args.camera_calibration and not args.live_geometry):
        if args.camera is not None or args.headless:
            parser.error("AI scene summaries and camera calibration are for recorded videos in the desktop window.")
    if args.camera_calibration:
        try:
            args.camera_calibration = CameraIntrinsics.read(args.camera_calibration)
        except (OSError, ValueError) as exc:
            parser.error(f"Invalid camera calibration: {exc}")
        if not args.live_geometry:
            args.depth = True
    if args.wearer_offset is not None:
        if (not args.live_geometry or args.camera_calibration is None
                or not all(math.isfinite(value) for value in args.wearer_offset)):
            parser.error("--wearer-offset requires live geometry, matching camera calibration and three finite distances.")
    if args.ai_scene:
        args.speak = True
        args.depth = True
    if args.depth_model and not args.live_geometry:
        if args.camera is not None:
            parser.error("--depth-model applies to recorded videos.")
        args.depth = True
    if args.camera is not None and args.camera < 0:
        parser.error("Camera index must be nonnegative.")
    if args.real_time and (args.camera is not None or args.headless and args.video is None):
        parser.error("--real-time applies to recorded videos.")
    if args.headless and args.depth and not args.real_time:
        parser.error("Use the desktop window to inspect depth, or use the prototype exporter for a depth log.")
    if args.speak_estimated_depth:
        if args.camera is not None or args.headless and not args.real_time:
            parser.error("--speak-estimated-depth requires video review. Use --real-time for headless playback.")
        args.speak = True
        args.depth = True
    if args.log and not args.headless:
        parser.error("--log requires --headless.")
    if args.duration is not None and (not args.headless or not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration requires headless mode and a positive finite number.")
    environ.setdefault("YOLO_AUTOINSTALL", "False")
    environ.setdefault("YOLO_OFFLINE", "True")
    environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    source = args.video if args.video is not None else (args.camera or 0)
    if args.headless:
        try:
            return headless(args, source)
        except OSError as exc:
            parser.exit(1, f"Drishti desktop: {exc}\n")
    try:
        from .window import launch
        launch(source, args)
    except (ImportError, RuntimeError) as exc:
        parser.exit(1, f"Drishti desktop: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
