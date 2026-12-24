"""Estimate changes in the camera view from widely distributed image features."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class ViewMotion:
    kind: str
    start_seconds: float
    end_seconds: float
    scale_change: float
    shift_x_fraction: float
    inliers: int


class ViewMotionEstimator:
    def __init__(self):
        self.previous_time = None
        self.increments = deque()

    def update(self, previous, current, size, seconds):
        start, self.previous_time = self.previous_time, seconds
        if start is None or previous is None or not 0 < seconds - start <= 0.45 or len(previous) < 16:
            self.increments.clear()
            return None
        transform, matches = cv2.estimateAffinePartial2D(previous, current, method=cv2.RANSAC,
                                                        ransacReprojThreshold=2.2)
        if transform is None or matches is None:
            self.increments.clear()
            return None
        inlier_points = previous[matches[:, 0] == 1]
        width, height = size
        center = np.array([width / 2, height / 2])
        quadrants = np.unique(inlier_points >= center, axis=0)
        inliers = len(inlier_points)
        scale = math.hypot(*transform[0, :2])
        if inliers < max(16, len(previous) * 0.60) or len(quadrants) < 3 or not 0.7 < scale < 1.35:
            self.increments.clear()
            return None
        dx, dy = transform[:, :2] @ center + transform[:, 2] - center
        rotation = math.atan2(transform[1, 0], transform[0, 0])
        self.increments.append((start, seconds, math.log(scale), dx / width, dy / height, rotation, inliers))
        while self.increments and seconds - self.increments[0][0] > 1.0:
            self.increments.popleft()
        if len(self.increments) < 3 or seconds - self.increments[0][0] < 0.5:
            return None
        first = self.increments[0][0]
        zoom, shift_x, shift_y, roll = [sum(row[i] for row in self.increments) for i in (2, 3, 4, 5)]
        kind = "uncertain"
        if abs(shift_x) > 0.085 and abs(shift_x) > max(abs(shift_y) * 1.5, abs(zoom) * 1.2):
            kind = "sweeping_left" if shift_x > 0 else "sweeping_right"
        elif (abs(zoom) > 0.05 and abs(shift_x) < 0.075 and abs(shift_y) < 0.075 and abs(roll) < 0.12
              and abs(zoom) >= 0.7 * sum(abs(row[2]) for row in self.increments)):
            kind = "approaching" if zoom > 0 else "receding"
        return ViewMotion(kind, first, seconds, math.expm1(zoom), shift_x, min(row[6] for row in self.increments))


def describe_view_motion(motion, focus=None):
    if motion is None:
        return ""
    if motion.kind == "approaching":
        if focus == "hanging clothes":
            return "The hanging clothes are getting closer in the camera view."
        return f"The {focus} is getting closer in the camera view." if focus else "The scene is getting closer in the camera view."
    if motion.kind == "receding":
        if focus == "hanging clothes":
            return "The hanging clothes are getting farther away in the camera view."
        return f"The {focus} is getting farther away in the camera view." if focus else "The scene is pulling away in the camera view."
    return {"sweeping_left": "The camera view is sweeping left.",
            "sweeping_right": "The camera view is sweeping right."}.get(motion.kind, "")


class MotionLandmarks:
    def __init__(self):
        self.tracks = {}

    def update(self, detections, width, height, seconds, motion):
        recent = {}
        candidates = []
        for item in detections:
            x1, y1, x2, y2 = item.box
            if (not 0.34 <= (x1 + x2) / (2 * width) <= 0.66 or x1 <= 4 or x2 >= width - 4
                    or y1 <= 4 or y2 >= height - 4 or item.label in {"person", "dog", "cat"}):
                continue
            size = math.sqrt(max(0, (x2 - x1) * (y2 - y1)))
            if size < 0.07 * min(width, height):
                continue
            history = self.tracks.get(item.track_id, ())
            samples = [(time, value) for time, value in history if seconds - time <= 1]
            recent[item.track_id] = [*samples, (seconds, size)]
            if motion is None or motion.kind not in {"approaching", "receding"} or len(samples) < 2:
                continue
            time, old_size = samples[0]
            change = size / old_size - 1
            if seconds - time >= 0.45 and abs(change) >= 0.08 and change * motion.scale_change > 0:
                candidates.append((size, item.score, item.track_id))
        self.tracks = recent
        return max(candidates)[2] if candidates else None
