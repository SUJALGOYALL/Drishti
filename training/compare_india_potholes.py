"""Compare the India pothole pilot with the live model on the same local boxes."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

import cv2

from prototype.tracking import overlap


ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = (0.15, 0.35, 0.50)


def pixel_boxes(label, width, height):
    boxes = []
    for line in label.read_text(encoding="ascii").splitlines():
        _, x, y, w, h = map(float, line.split())
        boxes.append(((x - w / 2) * width, (y - h / 2) * height,
                      (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def count_matches(predictions, references):
    unmatched = list(references)
    correct = 0
    for _, box in sorted(predictions, key=lambda pair: -pair[0]):
        index = max(range(len(unmatched)), key=lambda i: overlap(box, unmatched[i]), default=None)
        if index is not None and overlap(box, unmatched[index]) >= 0.5:
            unmatched.pop(index)
            correct += 1
    return correct, len(predictions) - correct, len(unmatched)


def score(model, dataset):
    images = sorted(path for path in (dataset / "images" / "val").iterdir() if path.is_file())
    if not images:
        raise ValueError("No validation images were found.")
    results = {level: dict(tp=0, fp=0, fn=0, negative_images_with_detections=0) for level in THRESHOLDS}
    timings = []
    for path in images:
        frame = cv2.imread(str(path))
        height, width = frame.shape[:2]
        references = pixel_boxes(dataset / "labels" / "val" / f"{path.stem}.txt", width, height)
        began = monotonic()
        prediction = model.predict(frame, imgsz=480, conf=min(THRESHOLDS), device="cpu", verbose=False)[0]
        timings.append((monotonic() - began) * 1000)
        boxes = [(confidence, box) for confidence, label, box in
                 zip(prediction.boxes.conf.tolist(), prediction.boxes.cls.tolist(), prediction.boxes.xyxy.tolist())
                 if prediction.names[int(label)] == "pothole"]
        for level, counts in results.items():
            selected = [box for box in boxes if box[0] >= level]
            tp, fp, fn = count_matches(selected, references)
            counts["tp"] += tp
            counts["fp"] += fp
            counts["fn"] += fn
            counts["negative_images_with_detections"] += int(not references and bool(selected))
    for counts in results.values():
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        counts["precision"] = round(tp / (tp + fp), 4) if tp + fp else None
        counts["recall"] = round(tp / (tp + fn), 4) if tp + fn else None
    return {"images": len(images), "median_inference_ms_including_warmup": round(median(timings), 1),
            "thresholds": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.weights.is_file() or args.output.exists():
        parser.error("Use existing pilot weights and a new JSON output filename.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "True")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics import YOLO, YOLOE

    mixed = YOLOE(str(ROOT / "models" / "yoloe-26s-seg.pt"), task="segment")
    mixed.load_prompt_embeddings(ROOT / "models" / "yoloe-26s-mixed.npz")
    report = {"source": "RDD2022 India filename-block validation, 480-pixel detector input", "box_match_iou": 0.5,
              "live_prompt_baseline": score(mixed, args.dataset),
              "pothole_pilot": score(YOLO(str(args.weights.resolve())), args.dataset)}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
