"""Compare replay object depth and depth rates with paired SANPO ZED samples."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .depth import estimate_object_depth
from .track_motion import MOBILE_LABELS, median_rate


def read_reference(path):
    raw = np.frombuffer(gzip.decompress(path.read_bytes()), dtype="<f2")
    height, width = map(int, raw[:2])
    if raw.size != height * width + 2 or min(height, width) <= 0:
        raise ValueError(f"Malformed SANPO ZED depth map {path.name}.")
    return raw[2:].reshape(height, width).astype(np.float32)


def evaluate(reference, run):
    source_indices = json.loads((reference / "source-frame-indices.json").read_text(encoding="utf-8"))
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if (summary["frames"] != len(source_indices) or summary["fps"] != 5
            or any(b - a != 3 for a, b in zip(source_indices, source_indices[1:]))):
        raise ValueError("The replay must use the aligned SANPO excerpt at 5 FPS.")
    size = summary["width"], summary["height"]
    pairs = []
    available_frames = 0
    with (run / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            index = row["frame"]
            path = reference / f"zed-{index:04d}.gz"
            if not path.is_file():
                continue
            depth = read_reference(path)
            if not np.isclose(depth.shape[1] / depth.shape[0], size[0] / size[1], rtol=0.005):
                raise ValueError("Reference and re-encoded RGB have different framing.")
            depth = cv2.resize(depth, size, interpolation=cv2.INTER_NEAREST)
            depth[(depth <= 0) | (depth >= 80) | ~np.isfinite(depth)] = np.nan
            available_frames += 1
            for item in row["detections"]:
                prediction = (item.get("depth") or {}).get("meters")
                mask = item.get("mask_polygon")
                if item["label"] not in MOBILE_LABELS or prediction is None or mask is None:
                    continue
                target = SimpleNamespace(box=item["box"], mask_polygon=mask)
                actual = estimate_object_depth(depth, target, 80).meters
                if actual is not None:
                    pairs.append({"track_id": item["track_id"], "label": item["label"], "frame": index,
                                  "seconds": row["seconds"], "source_frame": source_indices[index],
                                  "model_depth_m": round(prediction, 3), "stereo_depth_m": round(actual, 3)})
    tracks = defaultdict(list)
    for item in pairs:
        tracks[item["track_id"]].append(item)
    trends = []
    for track_id, rows in tracks.items():
        for end, row in enumerate(rows):
            window = [sample for sample in rows[:end + 1] if row["seconds"] - sample["seconds"] <= 2.0]
            times = [sample["seconds"] for sample in window]
            if len(times) < 4 or times[-1] - times[0] < 1 or np.diff(times).max() > 0.81:
                continue
            rates = [median_rate([(sample["seconds"], sample[key]) for sample in window])
                     for key in ("model_depth_m", "stereo_depth_m")]
            trends.append({"track_id": track_id, "label": row["label"], "from_seconds": times[0],
                           "to_seconds": times[-1], "samples": len(times),
                           "model_optical_depth_rate_mps": round(rates[0], 3),
                           "stereo_optical_depth_rate_mps": round(rates[1], 3)})
    errors = [abs(item["model_depth_m"] - item["stereo_depth_m"]) for item in pairs]
    trend_errors = [abs(item["model_optical_depth_rate_mps"] - item["stereo_optical_depth_rate_mps"]) for item in trends]
    return {"source": summary["source"], "reference": "SANPO-Real chest left ZED depth",
            "frames_with_stereo": available_frames, "matched_object_samples": len(pairs),
            "median_absolute_depth_error_m": round(float(np.median(errors)), 3) if errors else None,
            "p90_absolute_depth_error_m": round(float(np.percentile(errors, 90)), 3) if errors else None,
            "matched_trend_windows": len(trends),
            "median_absolute_optical_depth_rate_error_mps":
                round(float(np.median(trend_errors)), 3) if trend_errors else None,
            "scope": "same-frame instance regions, stereo relative to lens; overlapping trend windows",
            "depth_pairs": pairs, "trend_pairs": trends}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.reference, args.run)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print({key: value for key, value in result.items() if key not in ("depth_pairs", "trend_pairs")})


if __name__ == "__main__":
    main()
