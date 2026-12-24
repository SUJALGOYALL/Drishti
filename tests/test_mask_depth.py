from unittest import TestCase

import numpy as np

from prototype.depth import estimate_object_depth
from prototype.perception import Detection


class MaskDepthTests(TestCase):
    def test_foreground_mask_excludes_background_inside_box(self):
        depth = np.full((40, 40), 7.0)
        depth[8:22, 7:17] = 2.0
        box = (4, 4, 36, 36)
        polygon = ((7, 8), (16, 8), (16, 21), (7, 21))
        masked = Detection("chair", box, 0.8, mask_polygon=polygon)
        plain = Detection("chair", box, 0.8)
        self.assertEqual(estimate_object_depth(depth, masked, 20).meters, 2.0)
        self.assertNotEqual(estimate_object_depth(depth, plain, 20).meters, 2.0)
