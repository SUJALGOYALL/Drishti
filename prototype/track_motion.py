"""Review per-instance apparent motion and model depth trends in a recorded clip."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median


MOBILE_LABELS = {
    "person", "child", "car", "taxi", "van", "pickup truck", "truck", "bus", "minibus", "school bus",
    "delivery truck", "motorcycle", "motorcycle taxi", "bicycle", "scooter", "electric scooter",
    "auto rickshaw", "cycle rickshaw", "electric rickshaw", "tractor", "tractor trailer",
    "ambulance", "dog", "cow", "buffalo",
}
WINDOW_S = 2.0
MAX_GAP_S = 0.5
MIN_SPAN_S = 0.65


@dataclass(frozen=True)
class Sample:
    seconds: float
    scale: float | None
    side: str
    depth_m: float | None
    depth_iqr_m: float | None
    image_x_fraction: float


def valid_depth(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def sample_from(detection, seconds, width, height):
    left, top, right, bottom = detection["box"]
    size = math.sqrt(max(0, (right - left) * (bottom - top)))
    full_box = left > 3 and top > 3 and right < width - 3 and bottom < height - 3
    depth = detection.get("depth") or {}
    return Sample(seconds, size if full_box and size >= 0.045 * min(width, height) else None,
                  detection["sector"], valid_depth(depth.get("meters")), depth.get("spread_m"),
                  (left + right) / (2 * width))


def median_rate(pairs):
    """Estimate a robust slope for a short time series."""
    return median((b - a) / (end - start) for (start, a), (end, b) in combinations(pairs, 2) if end > start)


def scale_cues(samples):
    if any(sample.scale is None for sample in samples) or len(samples) < 4:
        return None, False
    if samples[-1].seconds - samples[0].seconds < MIN_SPAN_S:
        return None, False
    first = median(sample.scale for sample in samples[:2])
    last = median(sample.scale for sample in samples[-2:])
    slope = median_rate([(sample.seconds, math.log(sample.scale)) for sample in samples])
    ratio = last / first
    trend = ("getting_larger" if ratio >= 1.18 and slope > 0.12 else
             "getting_smaller" if ratio <= 1 / 1.18 and slope < -0.12 else "no_consistent_scale_change")
    peak = max(range(len(samples)), key=lambda index: samples[index].scale)
    consistent_side = samples[-1].side in {"left", "right"} and all(
        sample.side == samples[-1].side for sample in samples)
    passed = (consistent_side and 2 <= peak < len(samples) - 2
              and samples[peak].scale >= 1.30 * max(first, last)
              and samples[-1].seconds - samples[peak].seconds >= 0.45)
    return trend, passed


def depth_cues(samples):
    trailing = []
    for sample in reversed(samples):
        if sample.depth_m is None:
            break
        trailing.append(sample)
    if len(trailing) < 4 or trailing[0].seconds - trailing[-1].seconds < MIN_SPAN_S:
        return None
    recent = trailing[::-1]
    first = median(sample.depth_m for sample in recent[:2])
    last = median(sample.depth_m for sample in recent[-2:])
    spread = median(sample.depth_iqr_m or 0 for sample in recent)
    change = last - first
    margin = max(0.65, 2 * spread, first * 0.12)
    slope = median_rate([(sample.seconds, sample.depth_m) for sample in recent])
    consistent = abs(change) >= margin and slope * change > 0
    return {"samples": len(recent), "from_seconds": recent[0].seconds,
            "estimated_depth_change_m": round(change, 3),
            "trend": ("closing" if change < 0 else "receding") if consistent else "uncertain",
            "estimated_optical_depth_rate_mps": round(slope, 3) if consistent else None}


def observations(events, width, height):
    history = {}
    for frame in events:
        seconds = frame["seconds"]
        history = {track: samples for track, samples in history.items() if 0 <= seconds - samples[-1].seconds <= MAX_GAP_S}
        for item in frame["detections"]:
            label = item["label"]
            if label not in MOBILE_LABELS:
                continue
            track = item["track_id"]
            current = sample_from(item, seconds, width, height)
            samples = history.setdefault(track, [])
            if samples and seconds <= samples[-1].seconds:
                continue
            samples[:] = [sample for sample in samples if seconds - sample.seconds <= WINDOW_S]
            samples.append(current)
            trend, passed = scale_cues(samples)
            change = depth_cues(samples)
            camera_motion = frame.get("view_motion") or {}
            sweeping = camera_motion.get("kind") in {"sweeping_left", "sweeping_right"}
            agreement = None
            if change is not None and not sweeping:
                if change["trend"] == "closing" and trend == "getting_larger":
                    agreement = "camera_relative_closing_candidate"
                elif change["trend"] == "receding" and trend == "getting_smaller":
                    agreement = "camera_relative_receding_candidate"
            yield {"seconds": seconds, "frame": frame["frame"], "track_id": track, "label": label,
                   "side_in_camera_view": current.side, "image_center_x_fraction": round(current.image_x_fraction, 4),
                   "box_px": item["box"], "detection_score": item["score"],
                   "estimated_optical_depth_m": current.depth_m, "depth_iqr_m": current.depth_iqr_m,
                   "image_scale_trend": trend, "pass_shape_candidate": passed and not sweeping,
                   "consistent_motion_cue": agreement, "camera_view_motion": camera_motion.get("kind"),
                   "depth_trend": change}


def summarize(rows):
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["track_id"]].append(row)
    return [{"track_id": track, "labels": sorted({row["label"] for row in samples}), "samples": len(samples),
             "start_seconds": samples[0]["seconds"], "end_seconds": samples[-1]["seconds"],
             "with_model_depth": sum(row["estimated_optical_depth_m"] is not None for row in samples),
             "with_directional_depth_trend": sum((row["depth_trend"] or {}).get("trend") in {"closing", "receding"}
                                                 for row in samples),
             "image_scale_trends": dict(Counter(row["image_scale_trend"] for row in samples if row["image_scale_trend"])),
             "consistent_motion_cues": dict(Counter(row["consistent_motion_cue"] for row in samples
                                                    if row["consistent_motion_cue"])),
             "pass_shape_candidates": sum(row["pass_shape_candidate"] for row in samples)}
            for track, samples in tracks.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing prototype replay events")
    parser.add_argument("--output", type=Path, required=True, help="New motion report JSON file")
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    with (args.run / "events.jsonl").open(encoding="utf-8") as stream:
        rows = list(observations((json.loads(line) for line in stream), summary["width"], summary["height"]))
    result = {"source": summary["source"], "depth_model": summary.get("depth_model"),
              "time_reference": "clip seconds",
              "depth_reference": "experimental camera-axis model depth; slope is relative to the moving camera",
              "image_reference": "object box scale and image side; sensitive to camera rotation, movement and occlusion",
              "decision_scope": "recorded review; vehicle world speed and stopped state require independent pose and depth",
              "tracks": summarize(rows), "observations": rows}
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"{summary['source']}: {len(result['tracks'])} track IDs, {len(rows)} observations")


if __name__ == "__main__":
    main()
