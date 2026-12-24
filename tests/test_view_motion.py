from unittest import TestCase

import numpy as np

from prototype.view_motion import ViewMotionEstimator, describe_view_motion


class ViewMotionTests(TestCase):
    def setUp(self):
        self.size = (512, 320)
        self.center = np.array([256, 160], dtype=np.float32)
        self.points = np.array([(x, y) for x in range(60, 465, 80) for y in (55, 110, 210, 265)], dtype=np.float32)

    def measure(self, transform):
        estimator = ViewMotionEstimator()
        estimator.update(None, None, self.size, 0)
        previous = self.points
        for number in range(1, 5):
            current = transform(previous)
            result = estimator.update(previous, current, self.size, number * 0.2)
            previous = current
        return result

    def test_expansion_and_contraction_are_directional(self):
        for scale, expected in ((1.035, "approaching"), (0.965, "receding")):
            result = self.measure(lambda points: (points - self.center) * scale + self.center)
            self.assertEqual(result.kind, expected)
        self.assertIn("camera view", describe_view_motion(result, "suitcase"))

    def test_lateral_shift_is_distinguished_from_approach(self):
        result = self.measure(lambda points: points + np.array([-15, 0], dtype=np.float32))
        self.assertEqual(result.kind, "sweeping_right")

    def test_steady_view_and_features_in_one_area_withhold_motion(self):
        result = self.measure(lambda points: points)
        self.assertEqual(result.kind, "uncertain")
        self.assertEqual(describe_view_motion(result), "")
        self.points = self.points * 0.2
        self.assertIsNone(self.measure(lambda points: points * 1.04))
