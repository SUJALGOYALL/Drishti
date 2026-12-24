"""Run a local, one-class pothole experiment on the RDD2022 India archive."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import random
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def pothole_boxes(annotation):
    root = ET.fromstring(annotation)
    width, height = (int(root.findtext(f"size/{axis}")) for axis in ("width", "height"))
    if min(width, height) <= 0:
        raise ValueError("Invalid annotation dimensions.")
    boxes = []
    for obj in root.findall("object"):
        if obj.findtext("name") != "D40":
            continue
        left, top, right, bottom = (float(obj.findtext(f"bndbox/{key}"))
                                   for key in ("xmin", "ymin", "xmax", "ymax"))
        left, right = max(0, left), min(width, right)
        top, bottom = max(0, top), min(height, bottom)
        if right > left and bottom > top:
            boxes.append(((left + right) / (2 * width), (top + bottom) / (2 * height),
                          (right - left) / width, (bottom - top) / height))
    return boxes


def select(rows, count, rng):
    positives = [row for row in rows if row["boxes"]]
    negatives = [row for row in rows if not row["boxes"]]
    if not positives or not negatives:
        raise ValueError("Each split needs annotated images with and without potholes.")
    rng.shuffle(positives)
    rng.shuffle(negatives)
    positive_count = count // 2
    negative_count = count - positive_count
    chosen = positives[:positive_count] + negatives[:negative_count]
    extras = positives[positive_count:] + negatives[negative_count:]
    return sorted(chosen + extras[:count - len(chosen)], key=lambda row: row["id"])


def prepare(archive_path, output, train_count, val_count):
    rng = random.Random(SEED)
    with zipfile.ZipFile(archive_path) as archive:
        members = {}
        for member in archive.namelist():
            path = PurePosixPath(member)
            folders = {part.lower() for part in path.parts[:-1]}
            ext = path.suffix.lower()
            if {"india", "train"} <= folders and ext in {".jpg", ".jpeg", ".png", ".xml"}:
                members.setdefault(path.stem, {})["xml" if ext == ".xml" else "image"] = member
        records = []
        for name, source in sorted(members.items()):
            if {"xml", "image"} == source.keys():
                records.append({"id": name, "image": source["image"], "group": int(name.rsplit("_", 1)[-1]) // 100,
                                "boxes": pothole_boxes(archive.read(source["xml"]))})
        if not records:
            raise ValueError("Could not find labeled India training images in the original RDD2022 archive.")
        groups = sorted({record["group"] for record in records})
        rng.shuffle(groups)
        held_out = set(groups[:max(1, len(groups) // 5)])
        splits = {
            "train": select([row for row in records if row["group"] not in held_out], train_count, rng),
            "val": select([row for row in records if row["group"] in held_out], val_count, rng),
        }
        output.mkdir(parents=True, exist_ok=False)
        report = {"source": "RDD2022 India", "class": "pothole", "source_code": "D40", "seed": SEED,
                  "grouping": "numeric filename blocks of 100; locality and drive IDs unavailable", "splits": {}}
        for split, rows in splits.items():
            images, labels = output / "images" / split, output / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for row in rows:
                image = PurePosixPath(row["image"])
                (images / image.name).write_bytes(archive.read(row["image"]))
                (labels / (image.stem + ".txt")).write_text(
                    "".join("0 " + " ".join(f"{value:.7f}" for value in box) + "\n" for box in row["boxes"]),
                    encoding="ascii")
            stats = dict(Counter("positive" if row["boxes"] else "negative" for row in rows))
            report["splits"][split] = {"counts": stats, "images": [row["id"] for row in rows],
                                       "groups": sorted({row["group"] for row in rows}),
                                       "potholes": sum(len(row["boxes"]) for row in rows)}
            print(split, stats, report["splits"][split]["potholes"], "potholes", flush=True)
    (output / "data.yaml").write_text(
        f"path: {json.dumps(output.resolve().as_posix())}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: pothole\n", encoding="utf-8")
    (output / "dataset.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def train(data, output, weights, epochs, threads):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "True")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    YOLO(str(weights.resolve())).train(
        data=str(data.resolve()), project=str(output.resolve().parent), name=output.name, exist_ok=False,
        epochs=epochs, imgsz=320, batch=8, workers=0, device="cpu", seed=SEED, freeze=8, plots=False,
        mosaic=0, amp=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("archive", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--train-count", type=int, default=192)
    prep.add_argument("--val-count", type=int, default=96)
    fit = commands.add_parser("train")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--weights", type=Path, default=ROOT / "models" / "yolo11n.pt")
    fit.add_argument("--epochs", type=int, default=4)
    fit.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            if min(args.train_count, args.val_count) < 2:
                parser.error("Both splits need at least two images.")
            prepare(args.archive, args.output, args.train_count, args.val_count)
        else:
            if min(args.epochs, args.threads) < 1:
                parser.error("Epochs and threads must be positive.")
            if args.output.exists() or not args.weights.is_file() or not args.data.is_file():
                parser.error("Choose a new output folder and existing local weights and dataset YAML.")
            train(args.data, args.output, args.weights, args.epochs, args.threads)
    except (OSError, ValueError, RuntimeError, ET.ParseError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"India pothole experiment: {exc}\n")


if __name__ == "__main__":
    main()
