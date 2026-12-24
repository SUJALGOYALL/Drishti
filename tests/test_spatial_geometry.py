import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from desktop.spatial_review import review
from prototype.scene_context import CameraIntrinsics
from prototype.spatial_geometry import (
    WorldAssociations, confirmed_surface, describe_camera_motion, describe_object, describe_pairs, project_depth, viewer_axes,
)


class SpatialGeometryTests(TestCase):
    def test_project_depth_and_preserve_signs_and_unknowns(self):
        camera = CameraIntrinsics(3, 2, 2, 2, 1, 0)
        pose = np.array([[1, 0, 0, 3], [0, 0, 1, 4], [0, -1, 0, 5], [0, 0, 0, 1]], dtype=float)
        points = project_depth(np.array([[2, 2, 2], [0, 2, np.nan]]), camera, pose)
        np.testing.assert_allclose(points[0], [[2, 6, 5], [3, 6, 5], [4, 6, 5]])
        np.testing.assert_allclose(points[1, 1], [3, 6, 4])
        self.assertTrue(np.isnan(points[1, 0]).all())
        np.testing.assert_allclose((points[0, 2] - pose[:3, 3]) @ viewer_axes(pose), [1, 0, 2])

    def test_object_reports_distances_only_with_supported_reference(self):
        detection = SimpleNamespace(track_id=1, label="chair", score=0.9, box=(0, 0, 8, 8),
                                    mask_polygon=[[0, 0], [7, 0], [7, 7], [0, 7]])
        region = np.ones((8, 8), np.uint8)
        depth = np.full((8, 8), 2.0)
        y, x = np.indices(region.shape)
        world = np.stack((x / 10 + 0.65, np.full_like(x, 2), y / 10 + 0.85), axis=-1)
        axes = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
        center = np.array([0., 0., 1.2])
        obj, _ = describe_object(detection, region, depth, world, center, axes, {"world_z_m": 0.2}, None, None)
        self.assertEqual(obj["center_view_m"], [1.0, 0.0, 2.0])
        self.assertAlmostEqual(obj["azimuth_deg"], 26.57)
        self.assertEqual(obj["visible_height_above_floor_m"], [0.65, 1.35])
        self.assertIsNone(obj["wearer_range_m"])
        self.assertIsNone(obj["visible_top_below_ceiling_m"])
        obj, _ = describe_object(detection, region, depth, world, center, axes, None, None, [0.0, 0.0, -0.3])
        self.assertAlmostEqual(obj["wearer_range_m"], math.hypot(1, 2.3), places=4)
        self.assertIsNone(obj["visible_height_above_floor_m"])

    def test_reports_each_pair_and_withholds_missing_measurements(self):
        objects = [{"track_id": 1, "center_view_m": [0, 0, 0]}, {"track_id": 2, "center_view_m": [3, 4, 0]},
                   {"track_id": 3, "center_view_m": None}]
        pairs = describe_pairs(objects, {0: np.array([[0, 0, 0]]), 1: np.array([[2, 0, 0]])})
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0]["center_separation_m"], 5)
        self.assertEqual(pairs[0]["horizontal_center_separation_m"], 3)
        self.assertEqual(pairs[0]["sampled_visible_surface_gap_m"], 2)
        self.assertIsNone(pairs[1]["second_relative_to_first_m"])

    def test_reobservation_has_one_identity_per_frame(self):
        world = WorldAssociations()
        first = {"label": "chair", "center_world_m": [0, 0, 0]}
        close = {"label": "chair", "center_world_m": [0.1, 0, 0]}
        second = {"label": "chair", "center_world_m": [0.3, 0, 0]}
        world.update([first])
        world.update([close, second])
        self.assertEqual(first["world_id"], close["world_id"])
        self.assertNotEqual(first["world_id"], second["world_id"])

    def test_surface_requires_multiple_frames_and_motion_uses_start_axes(self):
        plane = {"world_z_m": -1, "points": 64, "horizontal_span": 0.5}
        self.assertIsNone(confirmed_surface(plane, [plane, plane]))
        self.assertEqual(confirmed_surface(plane, [plane, plane, plane])["confirming_frames"], 3)
        start = {"clip_seconds": 2, "world_camera_m": [0, 0, 1], "viewer_axes": [[1, 0, 0], [0, 0, 1], [0, 1, 0]]}
        end = {"clip_seconds": 6, "world_camera_m": [1, 2, 1], "viewer_axes": [[0, 0, 1], [-1, 0, 0], [0, 1, 0]]}
        movement = describe_camera_motion(start, end)
        self.assertEqual(movement["displacement_in_start_view_m"], [1.0, 0.0, 2.0])
        self.assertEqual(movement["heading_change_deg"], 90.0)

    @patch("desktop.spatial_review.select_scene_facts", return_value=({"objects": [1, 2], "relation": 0}, "test", None))
    def test_review_speaks_only_supported_geometry(self, selector):
        measured = {"track_id": 1, "score": 0.9, "label": "chair", "center_view_m": [1, 0, 2],
                    "camera_range_m": 2.236, "azimuth_deg": 26.57, "visible_height_above_floor_m": None,
                    "box_px": [0, 0, 100, 100]}
        unknown = dict(measured, track_id=2, label="towel", center_view_m=None, camera_range_m=None, azimuth_deg=None)
        duplicate = dict(measured, track_id=3, score=0.7, box_px=[0, 0, 50, 50])
        narration = review({"clip_seconds": 10, "objects": [unknown, measured, duplicate], "relations": []})
        self.assertEqual(narration["text"], "Chair 25 degrees to the right, about 2.2 meters from the camera. Towel in view.")
        self.assertEqual(selector.call_args.args[0]["objects"][0]["position"], [1, 0, 2])
