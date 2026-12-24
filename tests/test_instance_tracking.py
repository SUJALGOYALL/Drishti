from unittest import TestCase

from desktop.session import Observation, live_scene_phrase
from prototype.narration import ReplayNarrator
from prototype.perception import Detection
from prototype.tracking import ObjectTracker


def person_at(x, label="person"):
    return Detection(label, (x, 0, x + 30, 70), 0.9)


class InstanceTrackingTests(TestCase):
    def test_two_crossing_people_keep_distinct_ids_when_box_order_reverses(self):
        tracker = ObjectTracker()
        frames = [[person_at(0), person_at(54)], [person_at(12), person_at(42)],
                  [person_at(24), person_at(30)], [person_at(18), person_at(36)]]
        tracks = [tracker.update(frame, index * 0.2) for index, frame in enumerate(frames)]
        self.assertEqual([[item.track_id for item in frame] for frame in tracks],
                         [[1, 2], [1, 2], [1, 2], [2, 1]])

    def test_overlapping_people_have_unique_ids_and_reset_does_not_reuse_ids(self):
        tracker = ObjectTracker()
        first = tracker.update([person_at(0), person_at(8)], 0)
        second = tracker.update([person_at(0, "child"), person_at(8)], 0.2)
        self.assertEqual([obj.track_id for obj in second], [obj.track_id for obj in first])
        tracker.reset()
        self.assertEqual(tracker.update([person_at(0)], 1)[0].track_id, 3)

    def test_live_narrator_counts_separate_instances_with_same_label(self):
        tracker = ObjectTracker()
        reader = ReplayNarrator(count_instances=True)
        detections = [person_at(0), person_at(8)]
        reader.select(tracker.update(detections, 0), 200, 0, tracker.active_ids)
        selected = reader.select(tracker.update(detections, 0.2), 200, 0.2, tracker.active_ids)
        self.assertEqual([item.track_id for item in selected], [1, 2])
        observations = [Observation(item.track_id, item.label, item.box, "left", "middle") for item in selected]
        self.assertEqual(live_scene_phrase(observations, "camera"), "2 people on the left of the camera view.")
