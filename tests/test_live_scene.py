from unittest import TestCase

import numpy as np

from desktop.session import Observation, Snapshot
from prototype.live_scene import build_live_scene
from prototype.scene_context import CameraIntrinsics


class LiveSceneTests(TestCase):
    def setUp(self):
        self.camera = CameraIntrinsics(100, 80, 100, 100, 50, 40)
        self.snapshot = Snapshot(state="active", frame=np.zeros((80, 100, 3)), depth_samples=((50, 30, 2.0),), objects=(
            Observation(1, "door", (40, 30, 60, 50), "center", "middle", depth_m=2),
            Observation(2, "coat", (15, 15, 35, 25), "left", "upper", depth_m=3),
            Observation(3, "bag", (0, 55, 10, 65), "left", "lower"),
        ))

    def test_pair_offsets_follow_camera_axes(self):
        scene = build_live_scene(self.snapshot, self.camera, (0.0, 0.0, -0.2))
        door, coat, bag = scene["objects"]
        self.assertEqual(door["camera_xyz_m"], (0, 0, 2))
        self.assertEqual(scene["sampled_scene_xyz_m"], [(0.0, 0.2, 2.0)])
        self.assertEqual(coat["camera_xyz_m"], (-0.75, 0.6, 3))
        self.assertEqual(door["wearer_range_m"], 2.2)
        self.assertIsNone(bag["camera_xyz_m"])
        pair, missing = scene["relationships"][:2]
        self.assertEqual(pair["delta_xyz_m"], (-0.75, 0.6, 1))
        self.assertEqual(pair["delta_image_px"], (-25, -20))
        self.assertEqual(pair["heading"], "left, higher, farther")
        self.assertAlmostEqual(pair["separation_m"], (0.75 ** 2 + 0.6 ** 2 + 1) ** 0.5)
        self.assertIsNone(missing["separation_m"])

    def test_wearer_distance_requires_matching_calibration(self):
        wrong = CameraIntrinsics(200, 160, 100, 100, 50, 40)
        scene = build_live_scene(self.snapshot, wrong, (0, 0, -0.2))
        self.assertEqual(scene["intrinsics_source"], "resolution_mismatch_assumed_60_deg")
        self.assertIsNone(scene["wearer_offset_xyz_m"])
        self.assertIsNone(scene["objects"][0]["wearer_range_m"])
