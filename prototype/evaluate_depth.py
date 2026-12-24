"""Compare desktop depth estimates with physical measurements."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def evaluate_depth(run, measurements):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary.get("depth_reference") != "optical-axis-meters":
        raise ValueError("Use a completed replay run created with --depth.")

    with (run / "events.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    detections = {
        (row["frame"], detection["track_id"]): detection
        for row in rows for detection in row["detections"]
    }

    samples = []
    keys = set()
    with measurements.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"frame", "track_id", "measured_m"}.issubset(reader.fieldnames or ()):
            raise ValueError("CSV must contain frame, track_id and measured_m columns.")
        for row in reader:
            try:
                frame = int(row["frame"])
                track_id = int(row["track_id"])
                actual = float(row["measured_m"])
                if not (0 <= frame < summary["frames"] and track_id > 0 and math.isfinite(actual) and actual > 0):
                    raise ValueError("Expected a valid frame, positive track ID and positive measured depth.")
                key = (frame, track_id)
                if key in keys:
                    raise ValueError("Duplicate frame and track ID.")
                keys.add(key)
            except (TypeError, ValueError) as error:
                raise ValueError(f"CSV line {reader.line_num}: {error}") from error
            detection = detections.get(key)
            depth = detection.get("depth") if detection else None
            prediction = depth["meters"] if depth else None
            samples.append(dict(
                frame=frame, track_id=track_id, label=detection["label"] if detection else None,
                measured_m=actual, predicted_m=prediction,
                status=depth["status"] if depth else "no_detection",
                error_m=prediction - actual if prediction is not None else None,
            ))

    if not samples:
        raise ValueError("Add at least one measured row to the CSV.")
    errors = [sample["error_m"] for sample in samples if sample["error_m"] is not None]
    return dict(
        source=summary["source"], depth_reference=summary["depth_reference"],
        measured_samples=len(samples), estimated_samples=len(errors),
        median_absolute_error_m=median(map(abs, errors)) if errors else None,
        median_signed_error_m=median(errors) if errors else None, samples=samples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Replay output directory")
    parser.add_argument("measurements", type=Path, help="CSV of measurements in meters")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate_depth(args.run, args.measurements), indent=2))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Drishti depth evaluation: {error}\n")


if __name__ == "__main__":
    main()
