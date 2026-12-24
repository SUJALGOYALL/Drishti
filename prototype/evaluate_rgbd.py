"""Compare Drishti with paired, registered color and sensor-depth images."""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
from os import environ
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from .depth import MODEL_DIRECTORY, IndoorDepth, estimate_object_depth
from .perception import YoloDetector


ROOT = Path(__file__).resolve().parents[1]


def evaluate_rgbd(dataset, weights, units_per_meter, depth_model=None):
    if not math.isfinite(units_per_meter) or units_per_meter <= 0:
        raise ValueError("Depth units per meter must be positive.")
    if not weights.is_file():
        raise ValueError(f"Missing local detector weights: {weights}")
    colors = sorted(path for path in (dataset / "color").iterdir()
                    if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not colors:
        raise ValueError("No RGB images in the color directory.")
    if len({path.stem for path in colors}) != len(colors):
        raise ValueError("RGB images must have unique stems to match depth maps.")
    detector = YoloDetector(weights)
    model_path = depth_model or ROOT / "models" / MODEL_DIRECTORY
    model = IndoorDepth(model_path)
    samples = []
    for path in colors:
        color = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        depth_path = dataset / "depth" / f"{path.stem}.png"
        raw = cv2.imdecode(np.fromfile(depth_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if color is None or raw is None or raw.dtype != np.uint16 or raw.shape != color.shape[:2]:
            raise ValueError(f"{path.name}: expected a matching registered 16-bit depth PNG.")
        reference = raw.astype(np.float32) / units_per_meter
        reference[raw == 0] = np.nan
        detections = detector.detect(color)
        if not detections:
            continue
        prediction = model.predict(color)
        for detection in detections:
            estimated = estimate_object_depth(prediction, detection, model.max_depth)
            measured = estimate_object_depth(reference, detection, model.max_depth)
            error = (estimated.meters - measured.meters
                     if estimated.meters is not None and measured.meters is not None else None)
            samples.append(dict(image=path.name, **asdict(detection),
                                estimated=asdict(estimated), reference=asdict(measured), error_m=error))
    errors = [row["error_m"] for row in samples if row["error_m"] is not None]
    return dict(
        depth_model=model_path.name, image_pairs=len(colors), detection_boxes=len(samples), compared_boxes=len(errors),
        reference_depth_status=dict(Counter(row["reference"]["status"] for row in samples)),
        model_depth_status=dict(Counter(row["estimated"]["status"] for row in samples)),
        median_absolute_error_m=median(map(abs, errors)) if errors else None,
        median_signed_error_m=median(errors) if errors else None,
        largest_absolute_error_m=max(map(abs, errors), default=None),
        samples=samples,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder containing color and depth subfolders")
    parser.add_argument("--units-per-meter", type=float, default=1000, help="PNG units per meter (default: millimeters)")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "yolo11n.pt")
    parser.add_argument("--depth-model", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Write a new JSON report")
    args = parser.parse_args()
    try:
        environ.setdefault("YOLO_AUTOINSTALL", "False")
        environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
        environ.setdefault("YOLO_OFFLINE", "True")
        report = evaluate_rgbd(args.dataset, args.weights, args.units_per_meter, args.depth_model)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(f"Compared {report['compared_boxes']} of {report['detection_boxes']} boxes across "
              f"{report['image_pairs']} images. Report: {args.output}")
    except (ValueError, OSError, ImportError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Drishti RGB-D evaluation: {error}\n")


if __name__ == "__main__":
    main()
