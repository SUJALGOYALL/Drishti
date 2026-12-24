"""Read a calibrated replay frame aloud using only its logged observations."""

import argparse
import json
import math
from pathlib import Path

from .ai_scene import select_scene_facts, synthesize


def direction(angle):
    degrees = abs(round(angle / 5) * 5)
    if degrees < 10:
        return "ahead"
    side = "right" if angle > 0 else "left"
    return f"{degrees} degrees to the {side}"


def distance(meters):
    rounded = max(0.1, round(meters, 1))
    return f"about {rounded:g} " + ("meter" if rounded == 1 else "meters")


def contained_in(candidate, other):
    if candidate["label"] != other["label"]:
        return False
    left, top, right, bottom = candidate["box_px"]
    x1, y1, x2, y2 = other["box_px"]
    area = (right - left) * (bottom - top)
    shared = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
    return area > 0 and shared >= area * 0.9


def review(facts):
    distinct = []
    for item in sorted(facts["objects"], key=lambda item: -item["score"]):
        if not any(contained_in(item, other) for other in distinct):
            distinct.append(item)
    ordered = sorted(distinct, key=lambda item: (
        item["camera_range_m"] is None,
        not (item["camera_range_m"] is not None and item["camera_range_m"] <= 3
             and abs(item["azimuth_deg"]) <= 12 and item["label"] not in {"rug", "doormat"}),
        item["camera_range_m"] or float("inf"), -item["score"]))
    candidates = {obj["track_id"]: obj for obj in ordered[:9]}
    pairs = {index: pair for index, pair in enumerate(facts["relations"], 1)
             if pair["center_separation_m"] is not None and set(pair["tracks"]) <= candidates.keys()}
    ids = list(candidates)
    data = {
        "count": min(3, len(ids)),
        "coordinates": "meters from the camera lens [right, up, forward]",
        "camera_motion": facts.get("camera_motion"),
        "objects": [{"id": track, "label": obj["label"], "position": obj["center_view_m"],
                     "range_m": obj["camera_range_m"], "bearing_deg": obj["azimuth_deg"],
                     "elevation_deg": obj.get("elevation_deg"), "visible_extent_m": obj.get("visible_extent_m"),
                     "height_above_floor_m": obj["visible_height_above_floor_m"]}
                    for track, obj in candidates.items()],
        "relations": [{"id": index, "between": pair["tracks"],
                       "separation_m": pair["center_separation_m"]}
                      for index, pair in pairs.items()],
    }
    fallback = {"objects": ids[:data["count"]], "relation": 0}
    plan, provider, status = select_scene_facts(data, fallback, context_size=4096)
    lines = []
    for track in plan["objects"]:
        obj = candidates[track]
        label = obj["label"].capitalize()
        if obj["camera_range_m"] is None:
            lines.append(f"{label} in view.")
            continue
        phrase = f"{label} {direction(obj['azimuth_deg'])}, {distance(obj['camera_range_m'])} from the camera"
        if (height := obj["visible_height_above_floor_m"]) is not None and height[0] >= 0.15:
            phrase += f". Its visible top is {distance(height[1])} above the detected floor"
        lines.append(phrase + ".")
    if pair := pairs.get(plan["relation"]):
        first, second = (candidates[track]["label"] for track in pair["tracks"])
        lines.append(f"The {first} and {second} are {distance(pair['center_separation_m'])} apart, "
                     "measured between their visible centers.")
    return {"clip_seconds": facts["clip_seconds"], "provider": provider, "status": status, "plan": plan,
            "model_input": data, "text": " ".join(lines) or "No objects were logged at this sample."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Output directory from spatial_replay")
    parser.add_argument("--at", type=float, required=True, help="Clip time in seconds")
    parser.add_argument("--output", type=Path, help="Write the narration and model input as JSON")
    parser.add_argument("--wav", type=Path, help="Save a spoken version with the installed Piper voice")
    args = parser.parse_args()
    if not math.isfinite(args.at) or args.at < 0:
        parser.error("Clip time must be nonnegative and finite.")
    try:
        with (args.run / "narration-facts.jsonl").open(encoding="utf-8") as stream:
            facts = next((row for line in stream if abs((row := json.loads(line))["clip_seconds"] - args.at) <= 0.025), None)
        if facts is None:
            parser.error("This timestamp has no matched replay facts.")
        result = review(facts)
        print(result["text"])
        if result["status"]:
            print(result["status"])
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if args.wav:
            args.wav.write_bytes(synthesize(result["text"]))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Drishti spatial review: {exc}\n")


if __name__ == "__main__":
    main()
