"""Geometry for calibrated RGB-D frames in a gravity-aligned coordinate system."""

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .scene_context import CameraIntrinsics


def project_depth(depth_m, intrinsics: CameraIntrinsics, camera_to_world):
    """Return a world-space point at each pixel with valid optical-axis depth."""
    height, width = depth_m.shape
    if (width, height) != (intrinsics.width, intrinsics.height):
        raise ValueError("Depth dimensions must match the camera calibration.")
    y, x = np.indices(depth_m.shape, dtype=np.float32)
    z = np.where(np.isfinite(depth_m) & (depth_m >= 0.15) & (depth_m <= 8), depth_m, np.nan)
    camera = np.stack(((x - intrinsics.cx) * z / intrinsics.fx,
                       (y - intrinsics.cy) * z / intrinsics.fy, z), axis=-1)
    return camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]


def viewer_axes(camera_to_world):
    """Columns are horizontal right, gravity up, and horizontal forward in world coordinates."""
    forward = camera_to_world[:3, 2].copy()
    forward[2] = 0
    length = np.linalg.norm(forward)
    if length < 0.2:
        raise ValueError("The camera is tilted too far for a horizontal heading.")
    forward /= length
    up = np.array([0.0, 0.0, 1.0])
    return np.column_stack((np.cross(forward, up), up, forward))


def detection_region(detection, image_size, depth_shape):
    """Rasterize a detection polygon onto the depth image grid."""
    width, height = image_size
    dh, dw = depth_shape
    scale = np.array([dw / width, dh / height])
    region = np.zeros(depth_shape, dtype=np.uint8)
    if detection.mask_polygon is not None:
        polygon = np.rint((np.asarray(detection.mask_polygon) + 0.5) * scale - 0.5).astype(np.int32)
        cv2.fillPoly(region, [polygon], 1)
    else:
        x1, y1, x2, y2 = np.rint(np.asarray(detection.box) * np.tile(scale, 2)).astype(int)
        x1, x2 = max(0, x1), min(dw, x2)
        y1, y2 = max(0, y1), min(dh, y2)
        if x1 < x2 and y1 < y2:
            region[y1:y2, x1:x2] = 1
    return region


def horizontal_surface(world, excluded, camera_height, kind):
    """Look for a broad horizontal support plane in the visible background."""
    h, w = excluded.shape
    y0, y1 = (h // 2, h) if kind == "floor" else (0, h // 2)
    z = world[y0:y1:2, ::2, 2]
    rows, cols = np.indices(z.shape)
    valid = ~excluded[y0:y1:2, ::2] & np.isfinite(z)
    difference = camera_height - z if kind == "floor" else z - camera_height
    valid &= (difference >= (0.65 if kind == "floor" else 0.50)) & (difference <= 2.4)
    if np.count_nonzero(valid) < 55:
        return None
    levels = z[valid]
    quality = []
    histogram, edges = np.histogram(levels, bins=np.arange(levels.min(), levels.max() + 0.09, 0.045))
    for index in np.argsort(histogram)[-8:]:
        middle = (edges[index] + edges[index + 1]) / 2
        support = valid & (np.abs(z - middle) <= 0.045)
        count = int(np.count_nonzero(support))
        if count < 55:
            continue
        horizontal_span = float(np.ptp(cols[support])) / z.shape[1]
        vertical_span = float(np.ptp(rows[support])) / z.shape[0]
        if horizontal_span >= 0.35 and vertical_span >= 0.20:
            quality.append({"world_z_m": round(float(np.median(z[support])), 4), "points": count,
                            "horizontal_span": round(horizontal_span, 3)})
    return max(quality, key=lambda row: row["points"], default=None)


def confirmed_surface(candidate, nearby):
    """Confirm the tentative plane against other matched frames in the same world map."""
    if candidate is None:
        return None
    values = [row["world_z_m"] for row in nearby
              if row is not None and abs(row["world_z_m"] - candidate["world_z_m"]) <= 0.08]
    if len(values) < 3:
        return None
    return {"world_z_m": round(float(np.median(values)), 4), "confirming_frames": len(values),
            "in_frame_support_points": candidate["points"], "horizontal_span": candidate["horizontal_span"]}


def _point_list(array):
    return [round(float(value), 4) for value in array]


def describe_camera_motion(previous, current):
    """Express a pose-to-pose change using the starting camera's heading."""
    duration = current["clip_seconds"] - previous["clip_seconds"]
    if duration <= 0:
        return None
    prior_axes = np.asarray(previous["viewer_axes"])
    offset = np.subtract(current["world_camera_m"], previous["world_camera_m"]) @ prior_axes
    heading_in_previous_view = np.asarray(current["viewer_axes"])[:, 2] @ prior_axes
    return {"from_clip_seconds": previous["clip_seconds"], "duration_s": round(duration, 4),
            "displacement_in_start_view_m": _point_list(offset),
            "heading_change_deg": round(math.degrees(math.atan2(heading_in_previous_view[0],
                                                                heading_in_previous_view[2])), 2)}


def describe_object(detection, region, depth, world, origin, axes, floor, ceiling, wearer_offset):
    """Estimate visible surface geometry while keeping hidden extents unknown."""
    result = {"track_id": detection.track_id, "label": detection.label, "score": round(detection.score, 4),
              "box_px": list(detection.box), "mask_polygon_px": detection.mask_polygon,
              "geometry_status": "insufficient_depth", "center_world_m": None, "center_view_m": None,
              "camera_range_m": None, "wearer_range_m": None, "azimuth_deg": None, "elevation_deg": None,
              "near_observed_range_m": None, "visible_extent_m": None,
              "visible_height_above_floor_m": None, "visible_top_below_ceiling_m": None}
    inner = cv2.erode(region, np.ones((3, 3), dtype=np.uint8)).astype(bool)
    mask = region.astype(bool)
    finite = np.isfinite(world[:, :, 2])
    values = depth[inner & finite]
    result["valid_depth_fraction"] = round(float(np.count_nonzero(mask & finite) / max(1, np.count_nonzero(mask))), 3)
    if detection.mask_polygon is None:
        result["geometry_status"] = "instance_mask_unavailable"
        return result, None
    if len(values) < 12 or result["valid_depth_fraction"] < 0.35:
        return result, None
    q25, middle, q75 = np.quantile(values, (0.25, 0.50, 0.75))
    spread = float(q75 - q25)
    result["depth_iqr_m"] = round(spread, 4)
    if spread > max(0.35, float(middle) * 0.28):
        result["geometry_status"] = "ambiguous_depth_surfaces"
        return result, None
    margin = max(0.12, 1.7 * spread)
    surface = world[mask & finite & (np.abs(depth - middle) <= margin)]
    if len(surface) < 12:
        return result, None
    viewed = (surface - origin) @ axes
    center = np.median(viewed, axis=0)
    low, high = np.quantile(viewed, (0.05, 0.95), axis=0)
    bounds = dict(zip(("right_width", "up_height", "forward_depth"), _point_list(high - low)))
    right, up, forward = center
    wearer = None if wearer_offset is None else float(np.linalg.norm(center - wearer_offset))
    low_z, high_z = np.quantile(surface[:, 2], (0.05, 0.95))
    vertical = None if floor is None else _point_list(np.array([low_z, high_z]) - floor["world_z_m"])
    ceiling_gap = None if ceiling is None or ceiling["world_z_m"] <= high_z else round(ceiling["world_z_m"] - float(high_z), 4)
    result.update(geometry_status="visible_sensor_surface", center_world_m=_point_list(origin + axes @ center),
                  center_view_m=_point_list(center), camera_range_m=round(float(np.linalg.norm(center)), 4),
                  wearer_range_m=round(wearer, 4) if wearer is not None else None,
                  azimuth_deg=round(math.degrees(math.atan2(right, forward)), 2),
                  elevation_deg=round(math.degrees(math.atan2(up, math.hypot(right, forward))), 2),
                  near_observed_range_m=round(float(np.quantile(np.linalg.norm(viewed, axis=1), 0.05)), 4),
                  visible_extent_m=bounds, visible_height_above_floor_m=vertical,
                  visible_top_below_ceiling_m=ceiling_gap, surface_points=len(surface))
    return result, surface


def describe_pairs(objects, surfaces):
    """Report pairwise distance wherever both observations have visible surface evidence."""
    relations = []
    samples = {index: points[::max(1, math.ceil(len(points) / 768))] for index, points in surfaces.items()}
    trees = {index: cKDTree(points) for index, points in samples.items()}
    for left, first in enumerate(objects):
        for right in range(left + 1, len(objects)):
            second = objects[right]
            offset = distance = horizontal = gap = None
            if left in trees and right in trees:
                offset = np.subtract(second["center_view_m"], first["center_view_m"])
                distance = round(float(np.linalg.norm(offset)), 4)
                horizontal = round(math.hypot(offset[0], offset[2]), 4)
                near, _ = trees[left].query(samples[right])
                gap = round(float(np.min(near)), 4)
            relations.append({"tracks": [first["track_id"], second["track_id"]],
                              "world_ids": [first.get("world_id"), second.get("world_id")],
                              "second_relative_to_first_m": _point_list(offset) if offset is not None else None,
                              "center_separation_m": distance, "horizontal_center_separation_m": horizontal,
                              "sampled_visible_surface_gap_m": gap})
    return relations


class WorldAssociations:
    """Conservatively associate stationary objects across frames using world coordinates."""

    def __init__(self):
        self.objects = []

    def update(self, objects):
        candidates = []
        for index, item in enumerate(objects):
            item["world_id"] = None
            if item["center_world_m"] is None or item["label"] in {"person", "dog", "cat"}:
                continue
            center = np.asarray(item["center_world_m"])
            nearby = []
            for identity, landmark in enumerate(self.objects):
                if item["label"] != landmark["label"]:
                    continue
                distance = float(np.linalg.norm(center - np.median(landmark["centers"][-5:], axis=0)))
                if distance <= 0.45:
                    nearby.append((distance, identity))
            nearby.sort()
            if nearby and (len(nearby) == 1 or nearby[1][0] - nearby[0][0] > 0.12):
                candidates.append((nearby[0][0], index, nearby[0][1]))
        used = set()
        for _, index, identity in sorted(candidates):
            if identity in used:
                continue
            used.add(identity)
            item = objects[index]
            item["world_id"] = identity + 1
            self.objects[identity]["centers"].append(item["center_world_m"])
        for item in objects:
            if (item["world_id"] is None and item["center_world_m"] is not None
                    and item["label"] not in {"person", "dog", "cat"}):
                self.objects.append({"label": item["label"], "centers": [item["center_world_m"]]})
                item["world_id"] = len(self.objects)

    def landmarks(self):
        return [{"world_id": index, "label": item["label"], "observations": len(item["centers"]),
                 "representative_world_m": _point_list(np.median(item["centers"], axis=0))}
                for index, item in enumerate(self.objects, 1)]
