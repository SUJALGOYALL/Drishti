"""A timestamped scene record shared by the dashboard, narration, and replay logs."""

from dataclasses import asdict
import math

from prototype.live_scene import build_live_scene

from .ai_scene import select_scene_option


def scene_record(snapshot, stage, intrinsics=None):
    record = build_live_scene(snapshot, intrinsics) if snapshot.frame is not None else {
        "seconds": snapshot.seconds, "sample": snapshot.sample, "objects": [], "relationships": [],
        "sampled_scene_xyz_m": [], "unclassified_scene_point_indices": [],
    }
    for obj, observed in zip(record["objects"], snapshot.objects):
        obj["mask_polygon_px"] = observed.mask_polygon
        obj["optical_depth_m"] = observed.depth_m
    return {
        **record, "schema_version": 1, "stage": stage, "frame_index": snapshot.frame_index,
        "status": snapshot.state, "processing_ms": snapshot.processing_ms,
        "pose_status": "image_motion_only", "camera_pose_world": None,
        "view_motion": ({**asdict(snapshot.view_motion), "focus_track_id": snapshot.motion_focus}
                        if snapshot.view_motion is not None else None),
    }


def candidates(record):
    return sorted(
        (item for item in record["objects"] if not item["surface_review_candidate"]),
        key=lambda obj: (
            obj["camera_range_m"] is None,
            obj["camera_range_m"] if obj["camera_range_m"] is not None else math.inf,
            obj["region"].split()[-1] != "center",
            -obj["score"],
        ),
    )[:8]


def narrate_record(record, *, ai=False):
    items = candidates(record)
    count = min(len(items), 2 if ai else 1)
    by_id = {item["track_id"]: item for item in items}
    selection = {"objects": list(by_id)[:count], "relation": 0}
    provider = "Scene facts"
    if ai:
        if count < 2:
            return None, "insufficient_objects", ()
        payload = [{"id": item["track_id"], "label": item["label"], "view": item["region"],
                    "range_m": round(item["camera_range_m"], 1) if item["camera_range_m"] is not None else None}
                   for item in items[:5]]
        chosen, provider = select_scene_option(payload[0], payload[1:])
        if chosen is None:
            return None, provider, ()
        selection["objects"] = [payload[0]["id"], chosen]
    phrases = []
    for track_id in selection["objects"]:
        obj = by_id[track_id]
        region = obj["region"].split()[-1]
        direction = {"left": "on the left", "center": "ahead in the camera view", "right": "on the right"}[region]
        text = f'{obj["label"].capitalize()} {direction}'
        distance = obj["camera_range_m"]
        if distance is not None:
            rounded = round(distance, 1)
            text += " at less than half a meter" if rounded < 0.5 else f" at about {rounded:g} " + (
                "meter" if rounded == 1 else "meters")
        phrases.append(text + ".")
    return (" ".join(phrases) or None), provider, tuple(selection["objects"])
