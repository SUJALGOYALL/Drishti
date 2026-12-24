"""Check relative camera movement using tracked image features with measured depth."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .spatial_geometry import project_depth


def intrinsic_matrix(camera):
    return np.array([[camera.fx, 0, camera.cx], [0, camera.fy, camera.cy], [0, 0, 1]])


def compare_motion(previous, current):
    before, depth, camera, prior_pose, prior_time = previous
    after, next_depth, next_camera, next_pose, next_time = current
    result = {"from_clip_seconds": prior_time, "to_clip_seconds": next_time, "status": "insufficient_features"}
    corners = cv2.goodFeaturesToTrack(before, maxCorners=500, qualityLevel=0.01, minDistance=5,
                                     mask=(depth > 0).astype(np.uint8))
    if corners is None or len(corners) < 20:
        return result
    forward, forward_ok, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None)
    if forward is None:
        return result
    reverse, reverse_ok, _ = cv2.calcOpticalFlowPyrLK(after, before, forward, None)
    if reverse is None:
        return result
    error = np.linalg.norm((reverse - corners)[:, 0], axis=1)
    keep = (forward_ok[:, 0] != 0) & (reverse_ok[:, 0] != 0) & (error <= 0.7)
    x, y = np.rint(corners[keep, 0]).astype(np.int32).T
    xyz = project_depth(depth, camera, np.eye(4))[y, x]
    uv = forward[keep, 0]
    valid = np.isfinite(xyz).all(axis=1)
    xyz, uv = np.ascontiguousarray(xyz[valid]), np.ascontiguousarray(uv[valid])
    result["tracked_depth_features"] = len(xyz)
    if len(xyz) < 20:
        return result

    intrinsics = intrinsic_matrix(next_camera)
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        xyz, uv, intrinsics, None, iterationsCount=150, reprojectionError=1.5, flags=cv2.SOLVEPNP_EPNP
    )
    result["status"] = "insufficient_rigid_support"
    if not ok or inliers is None or len(inliers) < 16 or len(inliers) < 0.5 * len(xyz):
        return result
    ids = inliers[:, 0]
    if np.any(np.ptp(uv[ids], axis=0) < 20):
        return result
    rotation, translation = cv2.solvePnPRefineLM(xyz[ids], uv[ids], intrinsics, None, rotation, translation)
    result["image_inliers"] = len(ids)
    cols, rows = np.rint(uv[ids]).astype(int).T
    cols = np.clip(cols, 0, next_camera.width - 1)
    rows = np.clip(rows, 0, next_camera.height - 1)
    observed_depth = next_depth[rows, cols]
    known = observed_depth > 0
    predicted_z = (xyz[ids] @ cv2.Rodrigues(rotation)[0][2, :]) + translation[2, 0]
    supports_pose = known & (np.abs(observed_depth - predicted_z) <= 0.06 + 0.025 * observed_depth)
    result.update(status="insufficient_depth_agreement", depth_checks=int(np.count_nonzero(known)),
                  depth_inliers=int(np.count_nonzero(supports_pose)))
    if result["depth_inliers"] < max(16, 0.65 * result["depth_checks"]):
        return result
    ids = ids[supports_pose]
    rotation, translation = cv2.solvePnPRefineLM(xyz[ids], uv[ids], intrinsics, None, rotation, translation)
    rotation_matrix = cv2.Rodrigues(rotation)[0]
    measured = np.eye(4)
    measured[:3, :3] = rotation_matrix
    measured[:3, 3] = translation[:, 0]
    measured = np.linalg.inv(measured)
    reference = np.linalg.solve(prior_pose, next_pose)
    reprojected, _ = cv2.projectPoints(xyz[ids], rotation, translation, intrinsics, None)
    result.update(status="compared", inliers=len(ids),
                  rgbd_camera_delta_in_start_optical_m=measured[:3, 3].tolist(),
                  arkit_camera_delta_in_start_optical_m=reference[:3, 3].tolist(),
                  translation_error_m=float(np.linalg.norm(measured[:3, 3] - reference[:3, 3])),
                  rotation_error_deg=float(np.degrees(Rotation.from_matrix(
                      measured[:3, :3].T @ reference[:3, :3]).magnitude())),
                  median_reprojection_error_px=float(np.median(np.linalg.norm(reprojected[:, 0] - uv[ids], axis=1))))
    return result


def reobserved_objects(anchors):
    """Quantify changes in visible centers for already-associated object instances."""
    instances = {}
    for frame in anchors:
        for obj in frame["objects"]:
            if obj["world_id"] is not None and obj["center_world_m"] is not None:
                key = (obj["world_id"], obj["label"])
                instances.setdefault(key, []).append({"clip_seconds": frame["clip_seconds"],
                                                       "visible_center_world_m": obj["center_world_m"]})
    output = []
    for (world_id, label), observations in instances.items():
        if len(observations) < 2:
            continue
        centers = np.array([row["visible_center_world_m"] for row in observations])
        largest_shift = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1).max()
        output.append({"world_id": world_id, "label": label, "observations": observations,
                       "maximum_visible_center_shift_m": float(largest_shift)})
    return output
