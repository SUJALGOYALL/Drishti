"""Smoke test the dashboard with a real local replay and verify the saved scene journal."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen

from .dashboard import Dashboard, DashboardServer, ROOT, SAMPLE


DEFAULT_LIDAR = ROOT / "runs" / "spatial-expanded" / "living-room"


def box_overlap(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    union = (bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection
    return intersection / union if union > 0 else 0


def compare_lidar(lidar_run, video, depth):
    metadata = json.loads((lidar_run / "summary.json").read_text(encoding="utf-8"))
    if metadata.get("clip") != Path(video).name:
        raise ValueError("The LiDAR reference and the test video must be the same clip.")
    references = [json.loads(line) for line in (lidar_run / "spatial-events.jsonl").read_text(encoding="utf-8").splitlines()]
    matches = []
    comparable = 0
    for reference in references:
        if reference["status"] != "matched":
            continue
        seconds = reference["clip_seconds"]
        scene = min(depth, key=lambda record: abs(record["seconds"] - seconds))
        gap = abs(scene["seconds"] - seconds)
        if gap > 0.30:
            continue
        comparable += 1
        paired = set()
        for expected in reference["objects"]:
            if expected["camera_range_m"] is None:
                continue
            options = [(box_overlap(expected["box_px"], item["box_px"]), item) for item in scene["objects"]
                       if item["label"] == expected["label"] and item["camera_range_m"] is not None
                       and item["track_id"] not in paired]
            overlap, found = max(options, key=lambda pair: pair[0], default=(0, None))
            if overlap < 0.40:
                continue
            paired.add(found["track_id"])
            matches.append({"label": found["label"], "reference_seconds": seconds,
                            "scene_seconds": scene["seconds"], "time_gap_s": gap, "box_iou": overlap,
                            "reference_range_m": expected["camera_range_m"], "estimated_range_m": found["camera_range_m"],
                            "absolute_error_m": abs(expected["camera_range_m"] - found["camera_range_m"])})
    return {"reference": str(lidar_run), "comparable_snapshots": comparable, "matched_objects": len(matches),
            "median_absolute_error_m": median([row["absolute_error_m"] for row in matches]) if matches else None,
            "scope": "Same-clip replay comparison on matched objects only", "matches": matches}


def run(video, lidar_run=None, ai=False):
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_OFFLINE", "True")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    dashboard = Dashboard()
    with DashboardServer(0, dashboard) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()

        def get(path, data=None):
            headers = {"Content-Type": "application/json", "Origin": server.origin}
            request = Request(server.origin + path, headers=headers, data=json.dumps(data).encode() if data else None)
            with urlopen(request, timeout=4) as response:
                return response.read()

        try:
            assert b"Scene capture" in get("/")
            library = json.loads(get("/api/videos"))
            if video not in {item["id"] for item in library["videos"]}:
                raise ValueError("The test video must be listed in the local clips library.")
            started = json.loads(get("/api/start", {"mode": "replay", "video": video, "ai": ai}))
            preview_seen = speech_offer_seen = evidence_seen = False
            deadline = monotonic() + 145
            while monotonic() < deadline:
                state = json.loads(get("/api/state"))
                if state["state"] == "error":
                    raise RuntimeError(state["detail"])
                if not preview_seen and state.get("frame") is not None:
                    preview_seen = get("/api/preview.jpg?run=" + started["id"]).startswith(b"\xff\xd8")
                if not evidence_seen and state.get("depth") is not None:
                    evidence_seen = get(
                        "/api/evidence.jpg?run=" + started["id"] + f'&sample={state["depth"]["sample"]}'
                    ).startswith(b"\xff\xd8")
                speech_offer_seen |= state.get("narration") is not None
                if state.get("can_start") and state["state"] == "ended":
                    break
                sleep(0.15)
            else:
                raise TimeoutError("The real-time replay did not finish in time.")

            run_path = dashboard.run.folder
            lines = get(f'/download/{started["id"]}/events.jsonl').splitlines()
            rows = [json.loads(line) for line in lines]
            scenes = {(event["record"]["sample"], event["record"]["stage"]): event["record"]
                      for event in rows if event["type"] == "scene"}
            depth = [row for row in scenes.values() if row["stage"] == "depth"]
            if not preview_seen or not evidence_seen or not speech_offer_seen or not depth:
                raise RuntimeError("The replay did not produce video, fresh depth evidence, and narration.")
            for scene in depth:
                detection = scenes[(scene["sample"], "detection")]
                assert detection["frame_index"] == scene["frame_index"] and detection["seconds"] == scene["seconds"]
                assert {obj["track_id"] for obj in detection["objects"]} == {obj["track_id"] for obj in scene["objects"]}
            for row in rows:
                if row["type"] in ("narration", "ai_summary"):
                    offered = scenes[row["sample"], row["stage"]]
                    assert set(row["track_ids"]) <= {obj["track_id"] for obj in offered["objects"]}
            summary = json.loads(get(f'/download/{started["id"]}/summary.json'))
            if ai and not summary["ai_summaries"]:
                raise RuntimeError(f"No fresh AI summary was accepted. Inspect {run_path / 'events.jsonl'}.")
            if lidar_run is not None:
                comparison = compare_lidar(lidar_run, video, depth)
                comparison_path = run_path / "lidar-comparison.json"
                comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
                summary["lidar_comparison"] = {key: value for key, value in comparison.items() if key != "matches"}
                summary["lidar_comparison"]["file"] = str(comparison_path)
            print(json.dumps({"test": "Passed", "preview": preview_seen, "depth_evidence": evidence_seen,
                              "narration_offer": speech_offer_seen,
                              "scenes_with_3d_object": sum(any(obj["camera_xyz_m"] is not None
                                                              for obj in row["objects"]) for row in depth),
                              "saved_run": str(run_path), **summary}, indent=2))
        finally:
            if dashboard.run and not dashboard.run.closed:
                dashboard.run.stop()
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=SAMPLE, help="A video path relative to the local clips folder.")
    parser.add_argument("--lidar-run", type=Path, help="Optional spatial replay folder for this same video.")
    parser.add_argument("--ai", action="store_true", help="Also verify the optional local Ollama summary.")
    args = parser.parse_args()
    auto = DEFAULT_LIDAR if args.video == SAMPLE and DEFAULT_LIDAR.is_dir() else None
    run(args.video, args.lidar_run or auto, ai=args.ai)


if __name__ == "__main__":
    main()
