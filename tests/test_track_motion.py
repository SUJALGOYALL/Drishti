import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from prototype.compare_sanpo_depth import read_reference
from prototype.track_motion import Sample, depth_cues, observations, scale_cues


def sequence(sizes, depths, side="right"):
    return [Sample(index * 0.25, size, side, depth, 0.1, 0.8)
            for index, (size, depth) in enumerate(zip(sizes, depths))]


class TrackMotionTests(TestCase):
    def test_zed_header_is_not_counted_as_depth_pixels(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "zed-0000.gz"
            data = np.array([2, 3, 0, 3.5, 5, 9, 10, 12], dtype="<f2")
            path.write_bytes(gzip.compress(data.tobytes()))
            np.testing.assert_array_equal(read_reference(path), [[0, 3.5, 5], [9, 10, 12]])

    def test_closing_depth_and_apparent_size_are_separate(self):
        samples = sequence([30, 36, 44, 49, 55], [10, 9, 8, 7, 6])
        self.assertEqual(scale_cues(samples), ("getting_larger", False))
        fitted = depth_cues(samples)
        self.assertEqual(fitted["trend"], "closing")
        self.assertEqual(fitted["estimated_optical_depth_rate_mps"], -4)
        appearance_only = sequence([30, 36, 44, 49, 55], [None] * 5)
        self.assertIsNone(depth_cues(appearance_only))

    def test_lookalike_pass_shape_requires_a_full_box_and_same_side(self):
        samples = sequence([30, 32, 44, 50, 47, 32, 28], [None] * 7)
        self.assertTrue(scale_cues(samples)[1])
        cropped = sequence([30, 32, None, 50, 47, 32, 28], [None] * 7)
        self.assertEqual(scale_cues(cropped), (None, False))
        self.assertFalse(scale_cues(sequence([30, 32, 44, 50, 47, 32, 28], [None] * 7, "center"))[1])

    def test_each_person_has_own_history_and_gaps_expire_the_window(self):
        events = []
        for index, time in enumerate((0, 0.25, 0.5, 0.75, 1.5)):
            detections = [{"track_id": track, "label": "person", "sector": "right", "score": 0.9,
                           "box": [400, 100, 460, 260], "depth": {"meters": depth, "spread_m": 0.1}}
                          for track, depth in ((1, 10 - 2 * index), (2, 4 + 2 * index))]
            events.append({"frame": index, "seconds": time, "detections": detections})
        rows = list(observations(events, 640, 480))
        self.assertEqual([row["depth_trend"]["trend"] for row in rows if row["frame"] == 3],
                         ["closing", "receding"])
        self.assertTrue(all(row["depth_trend"] is None for row in rows if row["frame"] == 4))
