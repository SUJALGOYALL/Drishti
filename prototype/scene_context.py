"""Camera-relative facts from one analyzed video frame."""

from dataclasses import asdict, dataclass
from itertools import combinations
import json
import math


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def read(cls, path):
        values = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict) or set(values) != {"width", "height", "fx", "fy", "cx", "cy"}:
            raise ValueError("Calibration must contain width, height, fx, fy, cx and cy.")
        result = cls(**values)
        if (type(result.width) is not int or type(result.height) is not int or min(result.width, result.height) <= 0
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in (result.fx, result.fy, result.cx, result.cy))
                or min(result.fx, result.fy) <= 0
                or not (0 <= result.cx < result.width and 0 <= result.cy < result.height)):
            raise ValueError("Calibration dimensions, focal lengths and optical center are invalid.")
        return result

    def point(self, x, y, z):
        return ((x - self.cx) * z / self.fx, (y - self.cy) * z / self.fy, z)


@dataclass(frozen=True)
class SceneObject:
    track_id: int
    label: str
    box: tuple[int, int, int, int]
    sector: str
    vertical: str
    depth_m: float | None = None
    depth_spread_m: float | None = None
    score: float = 0.0
    camera_distance_m: float | None = None
    camera_point_m: tuple[float, float, float] | None = None
    image_center_px: tuple[float, float] | None = None
    azimuth_deg: float | None = None
    elevation_deg: float | None = None


@dataclass(frozen=True)
class Relation:
    relation_id: int
    first: int
    second: int
    horizontal: str | None
    nearer: int | None
    depth_difference_m: float | None
    point_separation_m: float | None
    second_minus_first_camera_m: tuple[float, float, float] | None = None
    second_minus_first_image_px: tuple[float, float] | None = None


@dataclass(frozen=True)
class SceneContext:
    seconds: float
    width: int
    height: int
    calibrated: bool
    objects: tuple[SceneObject, ...]
    relations: tuple[Relation, ...]

    def as_dict(self):
        return asdict(self)


def vertical_sector(box, height):
    center = (box[1] + box[3]) / (2 * height)
    if center < 1 / 3:
        return "upper"
    if center > 2 / 3:
        return "lower"
    return "middle"


def build_scene(seconds, width, height, observations, intrinsics=None):
    calibrated = intrinsics is not None and (intrinsics.width, intrinsics.height) == (width, height)
    objects = []
    for obs in observations:
        depth = obs.depth_m
        measured = depth is not None and math.isfinite(depth) and depth > 0
        x1, y1, x2, y2 = obs.box
        center_px = ((x1 + x2) / 2, (y1 + y2) / 2)
        point = intrinsics.point(*center_px, depth) if measured and calibrated else None
        azimuth = elevation = None
        if point is not None:
            right, down, forward = point
            azimuth = math.degrees(math.atan2(right, forward))
            elevation = math.degrees(math.atan2(-down, math.hypot(right, forward)))
        objects.append(SceneObject(obs.track_id, obs.label, obs.box, obs.sector, obs.vertical,
                                   depth if measured else None, obs.depth_spread_m if measured else None,
                                   obs.score, math.hypot(*point) if point is not None else None, point,
                                   center_px, azimuth, elevation))

    relations = []
    for index, (a, b) in enumerate(combinations(objects, 2), start=1):
        image_delta = (a.box[0] + a.box[2] - b.box[0] - b.box[2]) / (2 * width)
        horizontal = None
        if abs(image_delta) >= 0.12:
            horizontal = "left" if image_delta < 0 else "right"
        difference = nearer = separation = camera_delta = None
        if a.depth_m is not None and b.depth_m is not None:
            difference = abs(a.depth_m - b.depth_m)
            margin = max(0.6, ((a.depth_spread_m or 0) + (b.depth_spread_m or 0)) / 2)
            if difference > margin:
                nearer = a.track_id if a.depth_m < b.depth_m else b.track_id
        if a.camera_point_m is not None and b.camera_point_m is not None:
            separation = math.dist(a.camera_point_m, b.camera_point_m)
            camera_delta = tuple(second - first for first, second in zip(a.camera_point_m, b.camera_point_m))
        image_delta_px = tuple(second - first for first, second in zip(a.image_center_px, b.image_center_px))
        relations.append(Relation(index, a.track_id, b.track_id, horizontal, nearer, difference, separation,
                                  camera_delta, image_delta_px))
    return SceneContext(seconds, width, height, calibrated, tuple(objects), tuple(relations))
