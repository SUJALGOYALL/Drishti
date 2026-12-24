from unittest import TestCase
from unittest.mock import patch

from desktop.ai_scene import _choose, _render
from desktop.session import Observation
from prototype.scene_context import CameraIntrinsics, build_scene


class SceneContextTests(TestCase):
    def setUp(self):
        self.detections = (
            Observation(1, "coffee table", (280, 300, 360, 380), "center", "lower", 2, 0.2, 0.9),
            Observation(2, "couch", (410, 180, 590, 300), "right", "middle", 4, 0.4, 0.9),
        )

    def test_uncalibrated_scene_keeps_axial_gap_separate_from_point_distance(self):
        scene = build_scene(5.2, 640, 480, self.detections)
        relation = scene.relations[0]
        self.assertEqual(relation.depth_difference_m, 2)
        self.assertEqual(relation.nearer, 1)
        self.assertEqual(relation.horizontal, "left")
        self.assertIsNone(relation.point_separation_m)
        self.assertIsNone(relation.second_minus_first_camera_m)
        self.assertEqual(relation.second_minus_first_image_px, (180, -100))
        self.assertIsNone(scene.objects[1].camera_distance_m)
        text = _render(scene, {"objects": [1, 2], "relation": 1})
        self.assertIn("Near the center, I see a coffee table at about 2 meters", text)
        self.assertIn("On the right, I see a couch at about 4 meters", text)

    def test_matching_camera_intrinsics_enable_approximate_sampled_point_geometry(self):
        calibration = CameraIntrinsics(640, 480, 500, 500, 320, 240)
        scene = build_scene(5.2, 640, 480, self.detections, calibration)
        self.assertTrue(scene.calibrated)
        self.assertEqual(scene.objects[0].camera_point_m, (0, 0.4, 2))
        self.assertAlmostEqual(scene.relations[0].point_separation_m, 2.497, places=2)
        self.assertEqual(scene.objects[0].image_center_px, (320, 340))
        self.assertLess(scene.objects[0].elevation_deg, 0)
        self.assertEqual(scene.relations[0].second_minus_first_camera_m, (1.44, -0.4, 2))
        self.assertFalse(build_scene(5.2, 960, 540, self.detections, calibration).calibrated)

    def test_invalid_model_selection_cannot_add_objects_or_commands(self):
        scene = build_scene(5.2, 640, 480, self.detections)
        bad_response = {"message": {"content": '{"objects":[99],"relation":0,"message":"walk ahead"}'}}
        with patch("desktop.ai_scene._ensure_server"), patch("desktop.ai_scene._request", return_value=bad_response):
            plan, provider, _ = _choose(scene)
        self.assertEqual(provider, "observations")
        self.assertEqual(set(plan["objects"]), {1, 2})
        self.assertNotIn("walk", _render(scene, plan))

    def test_full_description_groups_duplicates_and_preserves_missing_depth(self):
        towel = Observation(3, "towel", (170, 20, 255, 150), "left", "upper", None, None, 0.9)
        other_towel = Observation(4, "towel", (70, 20, 135, 110), "left", "upper", 2, 0.2, 0.9)
        scene = build_scene(5.2, 640, 480, (*self.detections, towel, other_towel))
        text = _render(scene, {"objects": [1, 2, 3, 4], "relation": 0}, full=True)
        self.assertIn("2 towels high in view at about 2 meters, depth unknown for 1", text)
        self.assertIn("coffee table", text)
        self.assertIn("couch", text)

    def test_overview_says_shared_distances_once(self):
        second = Observation(3, "bottle", (480, 40, 540, 130), "right", "middle", 4, 0.1, 0.9)
        scene = build_scene(5.2, 640, 480, (*self.detections, second))
        text = _render(scene, {"objects": [1, 2, 3], "relation": 0})
        self.assertIn("a couch and a bottle, both at about 4 meters", text)
