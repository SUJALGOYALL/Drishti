from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

import cv2
import numpy as np

from desktop.dashboard_run import DashboardRun
from prototype.perception import Detection


class Camera:
    def __init__(self, _):
        self.frame = np.tile(np.linspace(40, 180, 128, dtype=np.uint8), (96, 1))
        self.frame = cv2.cvtColor(self.frame, cv2.COLOR_GRAY2BGR)

    def isOpened(self):
        return True

    def set(self, *_):
        return True

    def read(self):
        sleep(0.02)
        return True, self.frame.copy()

    def release(self):
        pass


class Detector:
    def __init__(self, _, **kwargs):
        pass

    def detect(self, frame):
        return [Detection("chair", (30, 15, 92, 80), 0.9)]


class Depth:
    max_depth = 20

    def __init__(self, _):
        pass

    def predict(self, frame):
        return np.full(frame.shape[:2], 2.0, dtype=np.float32)


def test_camera_recording_is_finalized_and_has_timestamped_depth_and_range_checks():
    with TemporaryDirectory() as folder, (
        patch("desktop.session.cv2.VideoCapture", Camera)
    ), patch("desktop.session.YoloDetector", Detector), patch("desktop.session.IndoorDepth", Depth):
        run = DashboardRun(Path(folder), 0, record=True)
        run.session.weights = Path(__file__)
        run.start()
        try:
            deadline = monotonic() + 5
            while monotonic() < deadline:
                state = run.state()
                if state["depth"] and state["depth"]["objects"]:
                    item = state["depth"]["objects"][0]
                    check = run.range_check(item["track_id"], 2.0, state["depth"]["sample"])
                    assert check["absolute_error_m"] < 0.1
                    break
                sleep(0.03)
            else:
                raise AssertionError(run.state().get("detail"))
        finally:
            run.stop()
            deadline = monotonic() + 4
            while not run.closed and monotonic() < deadline:
                sleep(0.03)
        assert run.closed
        assert run.state()["recording_saved"]
        assert (run.folder / "recording-frames.jsonl").stat().st_size
        assert '"type": "range_check"' in (run.folder / "events.jsonl").read_text(encoding="utf-8")
        # The writer is real OpenCV. Decode the fixture recording after release.
        reader = real_capture(str(run.folder / "recording.mp4"))
        try:
            assert reader.read()[0]
        finally:
            reader.release()


real_capture = cv2.VideoCapture
