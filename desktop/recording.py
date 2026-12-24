"""Write a silent local camera recording on a constant-rate clip timeline."""

import json

import cv2


class CameraRecorder:
    fps = 15.0

    def __init__(self, path, frame):
        height, width = frame.shape[:2]
        self.size = (width - width % 2, height - height % 2)
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not self.writer.isOpened():
            self.writer.release()
            raise OSError("Could not create an MP4 camera recording.")
        try:
            self.timestamps = path.with_name("recording-frames.jsonl").open("x", encoding="utf-8")
        except OSError:
            self.writer.release()
            raise
        self.count = 0
        self.previous = None
        self.origin = None

    def _write(self, frame, source_seconds):
        width, height = self.size
        if frame.shape[1] - width not in (0, 1) or frame.shape[0] - height not in (0, 1):
            raise ValueError("Camera resolution changed during recording.")
        self.writer.write(frame[:height, :width])
        self.timestamps.write(json.dumps({"frame": self.count, "clip_seconds": self.count / self.fps,
                                          "capture_seconds": source_seconds}) + "\n")
        self.count += 1

    def add(self, frame, source_seconds):
        if self.origin is None:
            self.origin = source_seconds
        target = round((source_seconds - self.origin) * self.fps)
        if target < self.count:
            return
        if target - self.count > self.fps * 2:
            raise OSError("Camera frames were interrupted. The recording was saved up to that point.")
        if self.previous is not None:
            while self.count < target:
                self._write(*self.previous)
        self._write(frame, source_seconds)
        self.previous = (frame, source_seconds)

    def close(self):
        self.writer.release()
        self.timestamps.close()
