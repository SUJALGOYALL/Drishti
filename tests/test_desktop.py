from pathlib import Path
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from desktop.speech import RecentSpeech

from desktop.session import (
    ROOT, Observation, Session, Snapshot, depth_review_phrase, image_issue, scene_description, vertical_sector,
)
from prototype.narration import ReplayNarrator
from prototype.perception import Detection
from prototype.tracking import ObjectTracker


def room():
    frame = np.full((96, 128, 3), 64, dtype=np.uint8)
    frame[:, :64] = 180
    return frame


class FixtureCapture:
    def __init__(self, frames, opened=True):
        self.frames = iter(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, _):
        return 5.0

    def set(self, _, value):
        return True

    def read(self):
        frame = next(self.frames, None)
        return frame is not None, frame

    def release(self):
        self.released = True


class FixtureDetector:
    def __init__(self, _, *, image_size=None):
        pass

    def detect(self, _):
        return [Detection("chair", (30, 15, 92, 80), 0.9)]


class DesktopTests(TestCase):
    def test_priority_speech_interrupts_routine_and_stale_waiting_speech_expires(self):
        from unittest.mock import Mock

        voice = Mock()
        now = Mock(return_value=0.1)
        speech = RecentSpeech(voice, 1.25, now=now)
        voice.is_idle.return_value = True
        speech.offer("Backpack.", 0.0)
        voice.is_idle.return_value = False
        now.return_value = 0.6
        speech.offer("Chair.", 0.5, priority=True)
        self.assertEqual(voice.say.call_args.args, ("Chair.",))
        speech.offer("Suitcase.", 0.6)
        now.return_value = 2.0
        voice.is_idle.return_value = True
        self.assertIsNone(speech.tick())
        self.assertEqual(voice.say.call_count, 2)

    def test_recent_waiting_speech_starts_when_voice_is_free(self):
        from unittest.mock import Mock

        voice = Mock()
        now = Mock(return_value=0.5)
        speech = RecentSpeech(voice, 1.25, now=now)
        voice.is_idle.return_value = False
        self.assertIsNone(speech.offer("Bottle.", 0.4))
        now.return_value = 1.0
        voice.is_idle.return_value = True
        self.assertEqual(speech.tick().text, "Bottle.")
        voice.say.assert_called_once_with("Bottle.", quick=True)

    def test_grouped_speech_can_finish_without_being_interrupted(self):
        from unittest.mock import Mock

        voice = Mock()
        now = Mock(return_value=0.0)
        speech = RecentSpeech(voice, 1.25, now=now, interrupt_priority=False)
        voice.is_idle.return_value = True
        speech.offer("Bottle. Pillow.", 0)
        voice.is_idle.return_value = False
        now.return_value = 0.8
        self.assertIsNone(speech.offer("Chair. Table.", 0.6, priority=True))
        voice.is_idle.return_value = True
        self.assertEqual(speech.tick().text, "Chair. Table.")

    def test_replay_groups_persistent_objects_without_repeating_a_label(self):
        tracker = ObjectTracker()
        reader = ReplayNarrator()
        objects = [Detection("chair", (20, 10, 50, 90), 0.9),
                   Detection("chair", (55, 10, 75, 90), 0.9),
                   Detection("bottle", (5, 30, 10, 70), 0.8),
                   Detection("pillow", (76, 35, 90, 65), 0.8)]
        initial = tracker.update(objects, 0)
        self.assertEqual(reader.select(initial, 100, 0, tracker.active_ids), [])
        visible = tracker.update(objects, 0.2)
        self.assertEqual(reader.select(visible, 100, 0.2, tracker.active_ids, ready=False), [])
        selected = reader.select(visible, 100, 0.4, tracker.active_ids)
        self.assertEqual([item.label for item in selected], ["chair", "bottle", "pillow"])
        reader.remember(selected, 0.4)
        self.assertEqual(reader.select(visible, 100, 1.2, tracker.active_ids), [])
        self.assertEqual(reader.select(visible, 100, 3, tracker.active_ids), [])

    def run_session(self, capture):
        snapshots = {}
        with (
            patch("desktop.session.cv2.VideoCapture", return_value=capture),
            patch("desktop.session.YoloDetector", FixtureDetector),
        ):
            session = Session(Path("fixture.mp4"), weights=ROOT / "desktop" / "session.py")
            session.start()
            deadline = monotonic() + 4
            try:
                while monotonic() < deadline:
                    snapshot = session.snapshot()
                    snapshots[(snapshot.state, snapshot.sample)] = snapshot
                    if snapshot.state in ("ended", "error"):
                        break
                    sleep(0.02)
                else:
                    self.fail("Session did not finish before timeout")
            finally:
                session.stop()
        self.assertTrue(capture.released)
        return list(snapshots.values())

    def test_session_announces_and_then_reports_darkness_and_end(self):
        frames = [room() for _ in range(5)] + [np.zeros((96, 128, 3), dtype=np.uint8) for _ in range(3)]
        snapshots = self.run_session(FixtureCapture(frames))
        self.assertIn("Chair.", [item.message for item in snapshots])
        limited = [item for item in snapshots if item.state == "limited"]
        self.assertTrue(limited)
        self.assertTrue(all(not item.objects and not item.message for item in limited))
        self.assertEqual(snapshots[-1].state, "ended")

    def test_unavailable_source_reports_error(self):
        snapshots = self.run_session(FixtureCapture([], opened=False))
        self.assertEqual(snapshots[-1].state, "error")
        self.assertIn("could not be opened", snapshots[-1].detail)

    def test_stale_snapshot_hides_old_information(self):
        session = Session(0)
        session._publish(Snapshot(state="active", captured_at=monotonic() - 3,
                                  frame=room(), message="Chair."))
        snapshot = session.snapshot()
        self.assertEqual(snapshot.state, "stale")
        self.assertIsNone(snapshot.frame)
        self.assertIsNone(snapshot.message)

    def test_live_camera_previews_and_announces_persistent_objects(self):
        class Camera(FixtureCapture):
            def read(self):
                sleep(0.06)
                return super().read()

        capture = Camera([room() for _ in range(15)])
        with (
            patch("desktop.session.cv2.VideoCapture", return_value=capture),
            patch("desktop.session.YoloDetector", FixtureDetector),
        ):
            session = Session(0, direction="camera", live_narration=True, weights=ROOT / "desktop" / "session.py")
            session.start()
            try:
                deadline = monotonic() + 3
                narration = None
                while monotonic() < deadline:
                    narration = session.take_narration()
                    if narration is not None:
                        break
                    sleep(0.02)
                self.assertIsNotNone(narration)
                self.assertEqual(narration.message, "Chair in the center of the camera view.")
                self.assertGreater(session.playback_frame()[0], 0)
            finally:
                session.stop()

    def test_live_depth_stays_with_its_detection_frame(self):
        from threading import Event

        predicting = Event()
        finish = Event()

        class Depth:
            max_depth = 20

            def predict(self, frame):
                predicting.set()
                finish.wait(2)
                return np.full(frame.shape[:2], 2.0)

        session = Session(0, live_narration=True, live_geometry=True)
        first = Snapshot(state="active", sample=1, seconds=1, captured_at=monotonic(), frame=room(),
                         objects=(Observation(1, "door", (30, 20, 96, 70), "center", "middle",
                                              mask_polygon=((30, 20), (96, 20), (96, 70), (30, 70))),))
        second = Snapshot(state="active", sample=2, seconds=1.2, captured_at=monotonic(), frame=room(),
                          objects=(Observation(2, "chair", (30, 20, 96, 70), "center", "middle"),))
        with patch("desktop.session.IndoorDepth", return_value=Depth()):
            session._depth_worker.start()
            try:
                session._publish(first)
                self.assertTrue(predicting.wait(2))
                session._publish(second)
                self.assertEqual(session.snapshot().sample, 2)
                finish.set()
                result = None
                deadline = monotonic() + 2
                while monotonic() < deadline and result is None:
                    result, _ = session.live_depth()
                    sleep(0.01)
                self.assertIsNotNone(result)
                self.assertEqual(result.sample, 1)
                self.assertEqual(result.objects[0].label, "door")
                self.assertEqual(result.objects[0].depth_m, 2)
                self.assertGreater(len(result.unclassified_depth_indices), 0)
                self.assertLess(len(result.unclassified_depth_indices), len(result.depth_samples))
                session._publish(Snapshot(state="active", sample=3, seconds=2, captured_at=monotonic(), frame=room()))
                deadline = monotonic() + 2
                while monotonic() < deadline:
                    result, _ = session.live_depth()
                    if result is not None and result.sample == 3:
                        break
                    sleep(0.01)
                self.assertEqual(result.sample, 3)
                self.assertFalse(result.objects)
                self.assertEqual(len(result.unclassified_depth_indices), len(result.depth_samples))
                session._publish(Snapshot(state="limited"))
                self.assertIsNone(session.live_depth()[0])
            finally:
                finish.set()
                session.stop()
                session._depth_worker.join(2)

    def test_next_frame_does_not_overwrite_waiting_narration(self):
        session = Session(Path("fixture.mp4"), realtime_review=True)
        session._publish(Snapshot(state="active", sample=1, message="Chair."))
        session._publish(Snapshot(state="active", sample=2))
        self.assertEqual(session.take_narration().message, "Chair.")
        self.assertIsNone(session.take_narration())
        session._publish(Snapshot(state="active", sample=3, message="Bottle."))
        session._publish(Snapshot(state="limited", sample=4))
        self.assertIsNone(session.take_narration())

    def test_even_low_detail_frame_and_empty_scene(self):
        self.assertIn("little detail", image_issue(np.full((96, 128, 3), 120, dtype=np.uint8)))
        self.assertIsNone(image_issue(room()))
        self.assertIn("don't have", scene_description(Snapshot(state="active"), "none"))

    def test_scene_summary_describes_image_regions_only_when_requested(self):
        self.assertEqual(vertical_sector((0, 0, 20, 20), 100), "upper")
        scene = Snapshot(state="active", objects=(
            Observation(1, "chair", (0, 0, 20, 20), "left", "upper"),
            Observation(2, "chair", (40, 60, 60, 80), "center", "lower"),
            Observation(3, "bottle", (20, 40, 30, 70), "left", "middle"),
        ))
        self.assertEqual(scene_description(scene, "none"), "I can see 2 chairs and a bottle.")
        self.assertIn("upper left of the camera view", scene_description(scene, "camera"))

    def test_spoken_depth_uses_camera_sectors_and_separates_vertical_position(self):
        chair = Observation(1, "chair", (30, 45, 60, 70), "center", "middle", 1.12)
        self.assertEqual(depth_review_phrase(chair, 90),
                         "Chair, center in the camera view. Estimated depth, about 1 meter.")
        bottle = Observation(2, "bottle", (61, 3, 69, 16), "right", "upper", 2.13)
        self.assertEqual(depth_review_phrase(bottle, 90),
                         "Bottle, slightly right and high in the camera view. Estimated depth, about 2 meters.")
        suitcase = Observation(3, "suitcase", (1, 45, 15, 70), "left", "middle")
        self.assertEqual(depth_review_phrase(suitcase, 90),
                         "Suitcase, left in the camera view. Depth unknown.")

    def test_video_waits_for_spoken_depth_acknowledgement(self):
        capture = FixtureCapture([room() for _ in range(6)])
        depth = type("FixtureDepth", (), {
            "max_depth": 20,
            "predict": lambda self, frame: np.full(frame.shape[:2], 2.0),
        })()
        with (
            patch("desktop.session.cv2.VideoCapture", return_value=capture),
            patch("desktop.session.YoloDetector", FixtureDetector),
            patch("desktop.session.IndoorDepth", return_value=depth),
        ):
            session = Session(Path("fixture.mp4"), weights=ROOT / "desktop" / "session.py",
                              depth_speech=True, wait_for_depth_speech=True)
            session.start()
            try:
                deadline = monotonic() + 4
                while not (snapshot := session.snapshot()).message and monotonic() < deadline:
                    sleep(0.02)
                self.assertIn("Estimated depth, about 2 meters.", snapshot.message)
                sleep(0.3)
                self.assertEqual(session.snapshot().sample, snapshot.sample)
                session.finish_review_sample(snapshot.sample)
                while session.snapshot().state != "ended" and monotonic() < deadline:
                    sleep(0.02)
                self.assertEqual(session.snapshot().state, "ended")
            finally:
                session.stop()

    def test_normal_speed_preview_moves_while_depth_is_running(self):
        from threading import Event

        estimating = Event()
        finish = Event()

        class SlowDepth:
            max_depth = 20

            def predict(self, frame):
                estimating.set()
                finish.wait(2)
                return np.full(frame.shape[:2], 2.0)

        capture = FixtureCapture([room() for _ in range(7)])
        with (
            patch("desktop.session.cv2.VideoCapture", return_value=capture),
            patch("desktop.session.YoloDetector", FixtureDetector),
            patch("desktop.session.IndoorDepth", return_value=SlowDepth()),
        ):
            session = Session(Path("fixture.mp4"), weights=ROOT / "desktop" / "session.py",
                              depth_speech=True, wait_for_depth_speech=True, realtime_review=True)
            session.start()
            try:
                self.assertTrue(estimating.wait(2))
                start = session.playback_frame()[0]
                deadline = monotonic() + 0.7
                while session.playback_frame()[0] <= start and monotonic() < deadline:
                    sleep(0.02)
                self.assertGreater(session.playback_frame()[0], start)
                finish.set()
                self.assertFalse(session._wait_for_depth_speech)
            finally:
                finish.set()
                session.stop()
