"""Own a camera or replay session, its scene journal and latency measurements."""

from collections import deque
import json
import math
from pathlib import Path
from statistics import median
from threading import RLock, Thread
from time import monotonic, sleep
from uuid import uuid4

from .runtime_scene import narrate_record, scene_record
from .session import LIVE_DEPTH_MAX_AGE, Session, STALE_AFTER


def latency_metrics(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    return {"count": len(ordered), "p50_ms": round(median(ordered), 1),
            "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 1)}


class DashboardRun:
    def __init__(self, root, source, *, record=False, ai=False, intrinsics=None):
        self.id = uuid4().hex
        self.folder = root / self.id
        self.folder.mkdir(parents=True)
        self.source = source
        self.calibration = intrinsics
        self.ai = ai
        self.ai_state = "Waiting for a depth observation" if ai else "Off"
        self.recording = self.folder / "recording.mp4" if record else None
        self.lock = RLock()
        self.latest = self.geometry = self.narration = self.ai_summary = None
        self.analysis_frame = self.geometry_frame = None
        self.last_narration = self.last_ai = -math.inf
        self.last_tracks = {}
        self.pending_ai = False
        self.observe_count = self.depth_count = self.ai_count = 0
        self.latencies = deque(maxlen=1024)
        self.speech_latencies = deque(maxlen=1024)
        self.range_checks = []
        self.offered = {}
        self.closed = False
        self.timing_origin = monotonic()
        self.started = self.timing_origin
        self.journal = (self.folder / "events.jsonl").open("x", buffering=1, encoding="utf-8")
        self.session = Session(source, direction="camera", realtime_review=isinstance(source, Path),
                               stream_geometry=True, recording_path=self.recording, on_scene=self.observe)
        self.write({"type": "session", "schema_version": 1, "source": self.source_name,
                    "source_path": str(source) if isinstance(source, Path) else None,
                    "weights": self.session.weights.name, "depth_model": self.session.depth_model.name,
                    "prompt_profile": self.session.prompt_embeddings.name if self.session.prompt_embeddings else None,
                    "ai_enabled": ai, "camera_recording": record})

    @property
    def source_name(self):
        return self.source.name if isinstance(self.source, Path) else f"Camera {self.source}"

    def write(self, event):
        row = json.dumps(event, ensure_ascii=False, allow_nan=False)
        if self.closed:
            return
        self.journal.write(row + "\n")

    def start(self):
        self.session.start()
        Thread(target=self.watch, daemon=True, name="Drishti run monitor").start()

    def watch(self):
        previous = None
        while True:
            snapshot = self.session.snapshot()
            with self.lock:
                if snapshot.state != previous:
                    previous = snapshot.state
                    self.write({"type": "status", "state": snapshot.state, "detail": snapshot.detail,
                                "elapsed_s": monotonic() - self.timing_origin})
                if snapshot.state == "error":
                    self.session.stop()
                    self.failure = snapshot.detail
                if self.session.finished:
                    self.finish()
                    return
            sleep(0.05)

    def finish(self):
        with self.lock:
            if self.closed:
                return
            report = self.metrics()
            report["timing_sample_window"] = 1024
            report["range_checks"] = list(self.range_checks)
            report["state"] = "error" if getattr(self, "failure", None) else self.session.snapshot().state
            report["source"] = self.source_name
            self.write({"type": "summary", **report})
            (self.folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            self.journal.close()
            self.closed = True

    def stop(self):
        self.session.stop()

    def metrics(self):
        return {"analysis_samples": self.observe_count, "depth_samples": self.depth_count, "ai_summaries": self.ai_count,
                "capture_to_scene": latency_metrics(self.latencies),
                "capture_to_browser_speech_start_report": latency_metrics(self.speech_latencies)}

    def observe(self, snapshot, stage):
        data = scene_record(snapshot, stage, self.calibration)
        now = monotonic()
        age = now - snapshot.captured_at
        with self.lock:
            if self.closed:
                return
            self.write({"type": "scene", "record": data, "capture_to_scene_ms": age * 1000,
                        "captured_elapsed_s": snapshot.captured_at - self.timing_origin})
            if snapshot.state != "active":
                self.latest = (data, snapshot.captured_at)
                self.geometry = self.geometry_frame = self.narration = None
                self.analysis_frame = snapshot.frame
                return
            if stage == "detection":
                self.observe_count += 1
                self.latencies.append(age * 1000)
                self.latest = (data, snapshot.captured_at)
                self.analysis_frame = snapshot.frame
            else:
                self.depth_count += 1
                if self.latest is None or self.latest[0]["status"] != "active":
                    return
                self.geometry = (data, snapshot.captured_at)
                self.geometry_frame = snapshot.frame
            limit = LIVE_DEPTH_MAX_AGE if stage == "depth" else STALE_AFTER
            if age > limit:
                return
            if stage == "depth" and self.ai and not self.pending_ai and now - self.last_ai >= 6:
                self.last_ai = now
                self.pending_ai = True
                self.ai_state = "Selecting scene facts"
                Thread(target=self.ai_description, args=(data, snapshot.captured_at), daemon=True).start()
            if now - self.last_narration >= 3 and (stage == "depth" or self.geometry is None
                    or now - self.geometry[1] > LIVE_DEPTH_MAX_AGE):
                text, provider, ids = narrate_record(data)
                if text and all(now - self.last_tracks.get(track, -math.inf) >= 9 for track in ids):
                    self.offer(data, snapshot.captured_at, text, provider, ids, limit)

    def ai_description(self, record, captured_at):
        try:
            text, provider, ids = narrate_record(record, ai=True)
            with self.lock:
                if self.closed:
                    return
                now = monotonic()
                if provider == "insufficient_objects":
                    self.ai_state = "Waiting for more observations"
                elif provider == "observations":
                    self.ai_state = "Local model unavailable or too slow"
                elif now - captured_at > LIVE_DEPTH_MAX_AGE:
                    self.ai_state = "Late summary skipped"
                elif text and self.latest is not None and self.latest[0]["status"] == "active" and (
                    self.session.snapshot().state == "active"
                ):
                    self.ai_state = f"Using {provider}"
                    self.ai_summary = {"text": text, "provider": provider, "track_ids": ids,
                                       "seconds": record["seconds"], "sample": record["sample"],
                                       "stage": record["stage"], "capture_to_ready_ms": (now - captured_at) * 1000}
                    self.ai_count += 1
                    self.write({"type": "ai_summary", **self.ai_summary})
                    visible_ids = {obj["track_id"] for obj in self.latest[0]["objects"]}
                    if now - self.last_narration >= 3 and set(ids) <= visible_ids:
                        self.offer(record, captured_at, text, provider, ids, LIVE_DEPTH_MAX_AGE)
                else:
                    self.ai_state = "Waiting for a fresh scene"
                self.write({"type": "ai_status", "sample": record["sample"], "status": self.ai_state,
                            "capture_to_result_ms": (now - captured_at) * 1000})
        finally:
            with self.lock:
                self.pending_ai = False

    def offer(self, record, captured, text, provider, ids, limit):
        now = monotonic()
        self.last_narration = now
        self.last_tracks = {track: seen for track, seen in self.last_tracks.items() if now - seen <= 60}
        self.last_tracks.update(dict.fromkeys(ids, now))
        message = {"id": uuid4().hex, "sample": record["sample"], "stage": record["stage"],
                   "seconds": record["seconds"], "text": text, "provider": provider, "track_ids": ids}
        self.narration = (message, captured, limit)
        self.offered = {key: value for key, value in self.offered.items() if now - value[0] <= 10}
        self.offered[message["id"]] = (captured, limit)
        self.write({"type": "narration", **message, "capture_to_ready_ms": (now - captured) * 1000})

    def speech_started(self, message_id):
        with self.lock:
            timing = self.offered.pop(message_id, None)
            if self.closed or timing is None:
                return
            captured, _ = timing
            milliseconds = (monotonic() - captured) * 1000
            self.speech_latencies.append(milliseconds)
            self.write({"type": "speech_start_report", "message_id": message_id, "capture_to_report_ms": milliseconds})

    def range_check(self, track_id, measured, sample):
        with self.lock:
            if self.closed or self.geometry is None or self.session.snapshot().state != "active":
                raise ValueError("Start capture and wait for a depth observation.")
            record, captured = self.geometry
            if record["sample"] != sample or monotonic() - captured > LIVE_DEPTH_MAX_AGE:
                raise ValueError("The scene changed. Hold the camera steady and retry.")
            row = next((obj for obj in record["objects"] if obj["track_id"] == track_id), None)
            if row is None or row["camera_range_m"] is None:
                raise ValueError("The selected object has no current range estimate.")
            result = {"type": "range_check", "sample": record["sample"], "seconds": record["seconds"],
                      "track_id": track_id, "label": row["label"], "measured_m": measured,
                      "estimated_m": row["camera_range_m"], "absolute_error_m": abs(row["camera_range_m"] - measured)}
            self.range_checks.append(result)
            self.write(result)
            return result

    def state(self):
        with self.lock:
            snapshot = self.session.snapshot()
            now = monotonic()
            latest = self.latest[0] if self.latest else None
            depth_age = now - self.geometry[1] if self.geometry else None
            depth = self.geometry[0] if (depth_age is not None and (depth_age <= LIVE_DEPTH_MAX_AGE or
                                                                   snapshot.state == "ended")) else None
            if snapshot.state not in ("active", "ended"):
                latest = depth = None
            preview = self.session.playback_frame()
            narration = None
            if self.narration and snapshot.state == "active":
                message, captured, limit = self.narration
                remaining = limit - (now - captured)
                if remaining > 0:
                    narration = {**message, "valid_for_ms": remaining * 1000}
            return {"id": self.id, "state": "error" if getattr(self, "failure", None) else snapshot.state,
                    "detail": getattr(self, "failure", None) or snapshot.detail, "source": self.source_name,
                    "mode": "camera" if isinstance(self.source, int) else "replay", "can_start": self.closed,
                    "frame": preview[0] if preview else None, "seconds": preview[2] if preview else snapshot.seconds,
                    "duration": self.session.video_duration, "scene": latest, "depth": depth,
                    "depth_age_ms": depth_age * 1000 if depth else None, "ai_state": self.ai_state,
                    "depth_problem": self.session.live_depth()[1], "narration": narration, "ai_summary": self.ai_summary,
                    "metrics": self.metrics(), "recording_requested": self.recording is not None,
                    "recording_saved": bool(self.closed and self.recording and self.recording.is_file()
                                            and self.recording.stat().st_size > 0), "range_checks": list(self.range_checks)}
