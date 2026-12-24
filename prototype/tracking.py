from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .perception import Detection
from .view_motion import ViewMotionEstimator


MAX_TRACK_GAP = 0.7
MIN_BOX_OVERLAP = 0.25


class CameraTranslation:
    """Estimate the dominant image shift between adjacent video frames."""

    def __init__(self):
        self.previous = None
        self.offset = (0.0, 0.0)
        self.view_estimator = ViewMotionEstimator()
        self.motion = None

    def update(self, frame, *, seconds=None):
        height, width = frame.shape[:2]
        scale = min(1.0, 512 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        gray = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY)
        source = target = None
        if self.previous is not None and self.previous.shape == gray.shape:
            points = cv2.goodFeaturesToTrack(self.previous, maxCorners=100, qualityLevel=0.01, minDistance=8)
            if points is not None:
                moved, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None)
                if moved is not None and status is not None:
                    valid = status[:, 0] == 1
                    source, target = points[valid, 0], moved[valid, 0]
                    shifts = target - source
                    if len(shifts) >= 8:
                        x, y = self.offset
                        self.offset = (
                            x + float(median(shifts[:, 0])) * width / size[0],
                            y + float(median(shifts[:, 1])) * height / size[1],
                        )
        self.previous = gray
        if seconds is not None:
            self.motion = self.view_estimator.update(source, target, size, seconds)
        return self.offset


@dataclass(frozen=True)
class TrackedDetection(Detection):
    track_id: int


@dataclass(frozen=True)
class Track:
    detection: TrackedDetection
    seconds: float
    offset: tuple[float, float]
    velocity: tuple[float, float]


def overlap(first, second):
    intersection = (
        max(0, min(first[2], second[2]) - max(first[0], second[0]))
        * max(0, min(first[3], second[3]) - max(first[1], second[1]))
    )
    if not intersection:
        return 0.0
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


class ObjectTracker:
    """Assign each detection to at most one track using overlap and motion."""

    def __init__(self):
        self.tracks: dict[int, Track] = {}
        self.next_track_id = 1

    @property
    def active_ids(self):
        return self.tracks.keys()

    def reset(self):
        self.tracks.clear()

    def update(self, detections, seconds, frame_offset=(0.0, 0.0)):
        self.tracks = {
            track_id: state
            for track_id, state in self.tracks.items()
            if seconds - state.seconds <= MAX_TRACK_GAP
        }
        active = list(self.tracks.items())
        costs = np.full((len(active), len(detections)), 1000.0)
        for row, (_, state) in enumerate(active):
            dx = frame_offset[0] - state.offset[0]
            dy = frame_offset[1] - state.offset[1]
            x1, y1, x2, y2 = state.detection.box
            shifted = (x1 + dx, y1 + dy, x2 + dx, y2 + dy)
            dt = seconds - state.seconds
            vx, vy = state.velocity
            predicted = (shifted[0] + vx * dt, shifted[1] + vy * dt,
                         shifted[2] + vx * dt, shifted[3] + vy * dt)
            for index, detection in enumerate(detections):
                if detection.label == state.detection.label or {detection.label, state.detection.label} == {"person", "child"}:
                    fixed_iou, motion_iou = overlap(detection.box, shifted), overlap(detection.box, predicted)
                    if max(fixed_iou, motion_iou) >= MIN_BOX_OVERLAP:
                        costs[row, index] = 1 - (0.25 * fixed_iou + 0.75 * motion_iou)

        rows, columns = linear_sum_assignment(costs)
        assigned = {index: active[row][0] for row, index in zip(rows, columns) if costs[row, index] <= 1}

        tracked = []
        for index, detection in enumerate(detections):
            track_id = assigned.get(index)
            velocity = (0.0, 0.0)
            if track_id is None:
                track_id = self.next_track_id
                self.next_track_id += 1
            else:
                state = self.tracks[track_id]
                dt = seconds - state.seconds
                if dt > 0:
                    previous, current = state.detection.box, detection.box
                    velocity = tuple(((current[axis] + current[axis + 2] - previous[axis] - previous[axis + 2]) / 2
                                      - frame_offset[axis] + state.offset[axis]) / dt for axis in (0, 1))
            observation = TrackedDetection(detection.label, detection.box, detection.score, track_id,
                                           mask_polygon=detection.mask_polygon)
            self.tracks[track_id] = Track(observation, seconds, frame_offset, velocity)
            tracked.append(observation)
        return tracked
