"""Build an inspectable camera-relative scene from one webcam analysis."""

from dataclasses import asdict
import math

from .scene_context import CameraIntrinsics, build_scene


ASSUMED_HORIZONTAL_FOV_DEG = 60
SURFACE_REVIEW_LABELS = {
    "pothole", "speed bump", "puddle", "flooded road", "open gutter", "storm drain", "open manhole",
    "broken curb", "cracked pavement", "uneven paving", "loose gravel", "construction trench",
    "ditch", "open excavation", "ice patch", "broken glass", "fallen tree branch",
    "standing water on steps", "water flowing across road", "open utility trench", "missing drain cover",
    "raised paving slab", "sunken paving slab", "damaged stair tread",
    "broken handrail", "low overhead beam", "overhanging tree branch", "low hanging wire",
    "debris on stairs", "fallen sign", "fallen traffic cone", "platform edge",
    "sewage overflow", "open sewer", "exposed manhole rim", "uncovered roadside drain",
    "animal droppings", "wet cement", "unmarked speed breaker", "partially submerged curb",
    "loose manhole cover", "exposed concrete edge", "deep muddy rut", "field bund",
}


def build_live_scene(snapshot, intrinsics=None, wearer_offset=None):
    height, width = snapshot.frame.shape[:2]
    calibrated = intrinsics is not None and (intrinsics.width, intrinsics.height) == (width, height)
    calibration = "camera_calibration"
    if not calibrated:
        calibration = "assumed_60_deg_horizontal_fov" if intrinsics is None else "resolution_mismatch_assumed_60_deg"
        focal_length = width / (2 * math.tan(math.radians(ASSUMED_HORIZONTAL_FOV_DEG / 2)))
        intrinsics = CameraIntrinsics(width, height, focal_length, focal_length, width / 2, height / 2)
        wearer_offset = None

    scene = build_scene(snapshot.seconds, width, height, snapshot.objects, intrinsics)
    objects = []
    for source, obj in zip(snapshot.objects, scene.objects):
        point = obj.camera_point_m
        xyz = (point[0], -point[1], point[2]) if point is not None else None
        left, top, right, bottom = obj.box
        u, v = (left + right) / 2, (top + bottom) / 2
        objects.append({"track_id": obj.track_id, "label": obj.label, "score": obj.score,
                        "surface_review_candidate": obj.label in SURFACE_REVIEW_LABELS,
                        "region": source.image_region, "box_px": obj.box, "center_px": (u, v),
                        "camera_xyz_m": xyz, "camera_range_m": obj.camera_distance_m,
                        "wearer_range_m": math.dist(xyz, wearer_offset) if xyz is not None and wearer_offset is not None else None,
                        "azimuth_deg": math.degrees(math.atan2(xyz[0], xyz[2])) if xyz is not None else None,
                        "elevation_deg": math.degrees(math.atan2(xyz[1], math.hypot(xyz[0], xyz[2])))
                        if xyz is not None else None,
                        "depth_status": source.depth_status, "depth_iqr_m": obj.depth_spread_m})

    by_id = {item["track_id"]: item for item in objects}
    pairs = []
    for pair in scene.relations:
        a, b = by_id[pair.first], by_id[pair.second]
        first, second = a["camera_xyz_m"], b["camera_xyz_m"]
        delta = tuple(end - start for start, end in zip(first, second)) if first and second else None
        pixel_delta = tuple(end - start for start, end in zip(a["center_px"], b["center_px"]))
        pairs.append({"from": pair.first, "to": pair.second, "delta_image_px": pixel_delta, "delta_xyz_m": delta,
                      "separation_m": pair.point_separation_m, "nearer_track_id": pair.nearer,
                      "heading": relative_heading(delta, pair.nearer, pair.second) if delta is not None else None})
    points = []
    for u, v, z in snapshot.depth_samples:
        x, y, _ = intrinsics.point(u, v, z)
        points.append((round(x, 3), round(-y, 3), round(z, 3)))
    return {"seconds": snapshot.seconds, "sample": snapshot.sample,
            "measurement": "monocular_model_estimate",
            "coordinate_system": "meters from the camera lens, +X right, +Y up, +Z forward in camera axes",
            "intrinsics_source": calibration, "intrinsics": asdict(intrinsics),
            "wearer_offset_xyz_m": wearer_offset, "objects": objects, "relationships": pairs,
            "sampled_scene_xyz_m": points,
            "unclassified_scene_point_indices": snapshot.unclassified_depth_indices}


def relative_heading(delta, nearer, second_id):
    x, y, _ = delta
    parts = []
    if abs(x) >= 0.10:
        parts.append("right" if x > 0 else "left")
    if abs(y) >= 0.10:
        parts.append("higher" if y > 0 else "lower")
    if nearer is not None:
        parts.append("nearer" if nearer == second_id else "farther")
    return ", ".join(parts)
