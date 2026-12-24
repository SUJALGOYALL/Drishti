"""Estimate optical-axis depth in meters from recorded indoor RGB frames."""

from dataclasses import dataclass

import cv2
import numpy as np


MODEL_DIRECTORY = "depth-anything-indoor-small"
BASE_MODEL_DIRECTORY = "depth-anything-indoor-base"
MODEL_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
LONG_EDGE = 518
PATCH_SIZE = 14


@dataclass(frozen=True)
class DepthEstimate:
    meters: float | None
    spread_m: float | None
    status: str


class IndoorDepth:
    def __init__(self, directory):
        if any(not (directory / name).is_file() for name in MODEL_FILES):
            raise ValueError(f"Indoor depth checkpoint is incomplete in {directory}. See docs/DESKTOP_DEPTH.md.")
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(directory, local_files_only=True,
                                                                 use_safetensors=True).eval()
        if self.model.config.depth_estimation_type != "metric":
            raise ValueError("Depth estimation requires a metric checkpoint.")
        self.max_depth = float(self.model.config.max_depth)

    def predict(self, frame):
        height, width = frame.shape[:2]
        scale = LONG_EDGE / max(height, width)
        size = {
            "height": max(2, round(height * scale / PATCH_SIZE)) * PATCH_SIZE,
            "width": max(2, round(width * scale / PATCH_SIZE)) * PATCH_SIZE,
        }
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, size=size, keep_aspect_ratio=False, return_tensors="pt")
        with self.torch.inference_mode():
            depth = self.model(**inputs).predicted_depth[0].float().cpu().numpy()
        return cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)


def estimate_box_depth(depth, box, max_depth):
    """Use the middle half of the box on both axes to reduce background pixels."""
    height, width = depth.shape
    x1, y1, x2, y2 = box
    margin_x, margin_y = (x2 - x1) / 4, (y2 - y1) / 4
    left, right = max(0, round(x1 + margin_x)), min(width, round(x2 - margin_x))
    top, bottom = max(0, round(y1 + margin_y)), min(height, round(y2 - margin_y))
    if left >= right or top >= bottom:
        return DepthEstimate(None, None, "empty_region")
    return summarize_depth(depth[top:bottom, left:right], max_depth)


def estimate_object_depth(depth, detection, max_depth):
    """Use foreground mask pixels when available, otherwise the existing box core."""
    if detection.mask_polygon is None:
        return estimate_box_depth(depth, detection.box, max_depth)
    height, width = depth.shape
    x1, y1, x2, y2 = detection.box
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    if x1 >= x2 or y1 >= y2:
        return DepthEstimate(None, None, "empty_region")
    polygon = np.asarray(detection.mask_polygon, dtype=np.int32) - (x1 - 1, y1 - 1)
    mask = np.zeros((y2 - y1 + 2, x2 - x1 + 2), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
    interior = cv2.distanceTransform(mask, cv2.DIST_L2, 3)[1:-1, 1:-1]
    keep = interior > max(1.0, 0.15 * float(interior.max()))
    return summarize_depth(depth[y1:y2, x1:x2][keep], max_depth)


def summarize_depth(values, max_depth):
    valid = values[np.isfinite(values)]
    if valid.size < max(16, 0.75 * values.size):
        return DepthEstimate(None, None, "insufficient_pixels")
    q25, median, q75 = map(float, np.percentile(valid, [25, 50, 75]))
    spread = q75 - q25
    if q25 < 0.1 or q75 >= max_depth * 0.99:
        return DepthEstimate(None, spread, "outside_model_range")
    if spread > max(0.35, 0.35 * median):
        return DepthEstimate(None, spread, "mixed_depth")
    return DepthEstimate(median, spread, "estimated")
