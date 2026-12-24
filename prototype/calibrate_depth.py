"""Fit a depth scale on measured replay clips and evaluate it on separate clips."""

import argparse
import json
from pathlib import Path
from statistics import median

from .evaluate_depth import evaluate_depth


def read_split(manifest, directory, name):
    seen = set()
    samples = []
    runs = manifest[name]
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"{name} must list at least one measured run.")
    for entry in runs:
        run = (directory / entry["run"]).resolve()
        report = evaluate_depth(run, directory / entry["measurements"])
        source = report["source"].casefold()
        if source in seen:
            raise ValueError(f"{name} reuses source video {report['source']!r}.")
        seen.add(source)
        samples.extend(dict(sample, source=report["source"]) for sample in report["samples"])
    return seen, samples


def compare(samples, scale):
    comparisons = []
    for sample in samples:
        guess = sample["predicted_m"]
        if guess is not None:
            estimate = guess * scale
            error = estimate - sample["measured_m"]
            comparisons.append((error, abs(error) / sample["measured_m"]))
    errors = [error for error, _ in comparisons]
    return dict(
        reference_samples=len(samples),
        estimated_samples=len(errors),
        within_20_percent=sum(relative <= 0.2 for _, relative in comparisons),
        median_absolute_error_m=median(map(abs, errors)) if errors else None,
        largest_absolute_error_m=max(map(abs, errors), default=None),
    )


def calibrate(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    fitting_sources, fitting = read_split(manifest, manifest_path.parent, "fit")
    evaluation_sources, evaluation = read_split(manifest, manifest_path.parent, "holdout")
    if fitting_sources & evaluation_sources:
        raise ValueError("Use different source recordings for fitting and holdout.")
    measured_distances = {item["measured_m"] for item in fitting if item["predicted_m"] is not None}
    if len(measured_distances) < 3 or max(measured_distances) - min(measured_distances) < 1:
        raise ValueError("The fit needs estimates at three distinct known depths spanning at least one meter.")
    if len({item["measured_m"] for item in evaluation}) < 3:
        raise ValueError("Include holdout measurements at three distinct depths.")
    # Give each measured distance equal weight even when one position has more samples.
    ratios = [
        median(item["measured_m"] / item["predicted_m"] for item in fitting
               if item["measured_m"] == meters and item["predicted_m"] is not None)
        for meters in sorted(measured_distances)
    ]
    scale = median(ratios)
    return dict(scale=scale, fit_range_m=[min(measured_distances), max(measured_distances)],
                uncalibrated_holdout=compare(evaluation, 1.0),
                calibrated_holdout=compare(evaluation, scale),
                holdout_samples=[
                    dict(sample, scaled_m=sample["predicted_m"] * scale if sample["predicted_m"] is not None else None)
                    for sample in evaluation
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON with fit and holdout sets of replay runs and CSV measurements")
    args = parser.parse_args()
    try:
        print(json.dumps(calibrate(args.manifest), indent=2))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"Drishti calibration: {error}\n")


if __name__ == "__main__":
    main()
