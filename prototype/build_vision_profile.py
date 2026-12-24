"""Prepare the local Drishti YOLOE profile for mixed indoor and outdoor scenes."""

import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
PROMPT_FILES = ("indoor-vision-prompts.txt", "spatial-extra-prompts.txt",
                "outdoor-evaluation-prompts.txt", "environment-coverage-prompts.txt", "india-environment-prompts.txt")


def mixed_labels():
    return list(dict.fromkeys(
        label for name in PROMPT_FILES
        for line in (MODELS / name).read_text(encoding="utf-8").splitlines()
        if (label := line.strip().casefold()) and not label.startswith("#")
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=MODELS / "yoloe-26s-mixed.npz")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix != ".npz":
        parser.error("The output must be an NPZ prompt profile.")
    if not (MODELS / "mobileclip2_b.ts").is_file():
        parser.error("Save the local MobileCLIP2 text encoder in models first.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("YOLO_OFFLINE", "True")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    from ultralytics import YOLOE

    os.chdir(MODELS)
    model = YOLOE("yoloe-26s-seg.pt", task="segment")
    labels = mixed_labels()
    model.set_classes(labels)
    model.save_prompt_embeddings(output)
    print(f"Saved {len(labels)} recognition prompts to {output}")


if __name__ == "__main__":
    main()
