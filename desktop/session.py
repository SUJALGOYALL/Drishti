"""Local desktop capture and recognition with a single latest-frame buffer."""

from collections import Counter
from dataclasses import dataclass, replace
import math
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import numpy as np

from prototype.depth import MODEL_DIRECTORY, IndoorDepth, estimate_object_depth
from prototype.live_scene import SURFACE_REVIEW_LABELS
from prototype.narration import PRIORITY_LABELS, Narrator, ReplayNarrator, sector
from prototype.perception import YoloDetector
from prototype.scene_context import vertical_sector
from prototype.tracking import CameraTranslation, ObjectTracker
from prototype.view_motion import MotionLandmarks, ViewMotion

from .recording import CameraRecorder


ROOT = Path(__file__).resolve().parents[1]
START_TIMEOUT = 75
STALE_AFTER = 1.25
LIVE_DEPTH_INTERVAL = 0.9
LIVE_DEPTH_MAX_AGE = 2.5
SAMPLE_PERIOD = 0.20
REALTIME_IMAGE_SIZE = 480
LIVE_INDOOR_WEIGHTS = ROOT / "models" / "yoloe-26s-seg.pt"
LIVE_INDOOR_PROMPTS = ROOT / "models" / "yoloe-26s-live.npz"
LIVE_MIXED_PROMPTS = ROOT / "models" / "yoloe-26s-mixed.npz"


@dataclass(frozen=True)
class Observation:
    track_id: int
    label: str
    box: tuple[int, int, int, int]
    sector: str
    vertical: str
    depth_m: float | None = None
    depth_spread_m: float | None = None
    score: float = 0.0
    mask_polygon: tuple[tuple[int, int], ...] | None = None
    depth_status: str | None = None

    @property
    def image_region(self):
        if self.vertical == "middle":
            return self.sector
        return f"{self.vertical} {self.sector}"


@dataclass(frozen=True)
class Snapshot:
    state: str = "starting"
    detail: str = "Loading local models."
    sample: int = 0
    captured_at: float = 0.0
    seconds: float = 0.0
    processing_ms: float = 0.0
    frame: np.ndarray | None = None
    objects: tuple[Observation, ...] = ()
    message: str | None = None
    message_priority: bool = False
    message_track_ids: tuple[int, ...] = ()
    view_motion: ViewMotion | None = None
    motion_focus: int | None = None
    depth_samples: tuple[tuple[int, int, float], ...] = ()
    unclassified_depth_indices: tuple[int, ...] = ()
    frame_index: int | None = None


def image_issue(frame):
    small = cv2.resize(frame, (96, 72), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if float(np.percentile(gray, 90)) < 32:
        return "The image is too dark. Check the lighting or camera cover."
    if float(gray.std()) < 5:
        return "The camera image has too little detail. Check the lens and its view."
    return None


class Session:
    def __init__(self, source: int | Path, direction="none", depth=False, weights=None, depth_speech=False,
                 wait_for_depth_speech=False, realtime_review=False, depth_model=None, live_narration=False,
                 live_geometry=False, stream_geometry=False, recording_path=None, on_scene=None):
        self.source = source
        self.direction = direction
        self.depth_speech = depth_speech
        self.realtime_review = realtime_review and isinstance(source, Path)
        self.stream_geometry = stream_geometry
        self.recording_path = recording_path
        self.on_scene = on_scene
        self.live_narration = (live_narration or stream_geometry) and isinstance(source, int)
        self.live_geometry = stream_geometry or (live_geometry and self.live_narration)
        self.continuous_preview = self.realtime_review or self.live_narration
        self._wait_for_depth_speech = wait_for_depth_speech and depth_speech and not self.realtime_review
        self._reviewed_sample = 0
        self.depth = depth or depth_speech or (depth_model is not None and not self.live_geometry)
        self.depth_model = depth_model or ROOT / "models" / MODEL_DIRECTORY
        live_weights = (self.live_narration or stream_geometry) and LIVE_INDOOR_WEIGHTS.is_file() and (
            LIVE_INDOOR_PROMPTS.is_file() or LIVE_INDOOR_WEIGHTS.with_suffix(".npz").is_file()
            or (self.live_geometry and not stream_geometry and LIVE_MIXED_PROMPTS.is_file())
        )
        self.weights = weights or (LIVE_INDOOR_WEIGHTS if live_weights else ROOT / "models" / "yolo11n.pt")
        self.prompt_embeddings = None
        if (self.live_narration or stream_geometry) and self.weights.resolve() == LIVE_INDOOR_WEIGHTS:
            if self.live_geometry and not stream_geometry and LIVE_MIXED_PROMPTS.is_file():
                self.prompt_embeddings = LIVE_MIXED_PROMPTS
            elif LIVE_INDOOR_PROMPTS.is_file():
                self.prompt_embeddings = LIVE_INDOOR_PROMPTS
        self._lock = Condition()
        self._stop = Event()
        self._halt_capture = Event()
        self._ready = Event()
        self._speech_ready = Event()
        self._speech_ready.set()
        self._scene_depth_requested = Event()
        self._latest = None
        self._display = None
        self.video_duration = None
        self._input_done = False
        self._input_error = None
        self._snapshot = Snapshot()
        self._scene_snapshot = None
        self._live_depth_snapshot = None
        self._live_depth_error = None
        self._live_depth_epoch = 0
        self._pending_narration = None
        self._started = monotonic()
        self._capture = Thread(target=self._capture_loop, name="Drishti capture", daemon=True)
        self._analysis = Thread(target=self._analyze, name="Drishti analysis", daemon=True)
        self._depth_worker = (Thread(target=self._analyze_live_depth, name="Drishti live depth", daemon=True)
                              if self.live_geometry else None)

    def start(self):
        self._capture.start()
        self._analysis.start()
        if self._depth_worker:
            self._depth_worker.start()

    @property
    def finished(self):
        return not any(worker.is_alive() for worker in (self._capture, self._analysis, self._depth_worker) if worker)

    def stop(self):
        with self._lock:
            self._stop.set()
            self._halt_capture.set()
            self._pending_narration = None
            self._lock.notify_all()

    def snapshot(self):
        with self._lock:
            snapshot = self._snapshot
            capture_error = self._input_error
        if self._stop.is_set():
            return Snapshot(state="stopped", detail="Stopped.", sample=snapshot.sample)
        if capture_error:
            return Snapshot(state="error", detail=capture_error, sample=snapshot.sample)
        if snapshot.state == "starting" and monotonic() - self._started > START_TIMEOUT:
            return Snapshot(state="error", detail="The camera or model did not start in time.")
        if (isinstance(self.source, int) and snapshot.state in ("active", "limited")
                and monotonic() - snapshot.captured_at > STALE_AFTER):
            return replace(snapshot, state="stale", detail="Analysis is delayed. Live observations are paused.",
                           frame=None, objects=(), message=None)
        return snapshot

    def finish_review_sample(self, sample):
        with self._lock:
            self._reviewed_sample = max(self._reviewed_sample, sample)
            self._lock.notify_all()

    def set_speech_ready(self, ready):
        if ready:
            self._speech_ready.set()
        else:
            self._speech_ready.clear()

    def request_scene_depth(self):
        if self.depth and isinstance(self.source, Path):
            self._scene_depth_requested.set()

    def playback_frame(self):
        with self._lock:
            return None if self._stop.is_set() else self._display

    def take_narration(self):
        with self._lock:
            pending = self._pending_narration
            self._pending_narration = None
            return pending

    def scene_snapshot(self, *, current_only=False):
        with self._lock:
            current = self._snapshot
            if self._stop.is_set() or self._input_error or current.state not in ("active", "ended"):
                return None
            if (not current_only and self._scene_snapshot is not None
                    and current.seconds - self._scene_snapshot.seconds <= 1.5):
                previous = {obj.track_id for obj in self._scene_snapshot.objects}
                if any(obj.track_id in previous for obj in current.objects):
                    return self._scene_snapshot
            return current if current.frame is not None and current.objects else None

    def _publish(self, snapshot):
        with self._lock:
            self._snapshot = snapshot
            if snapshot.state == "active" and any(obj.depth_m is not None for obj in snapshot.objects):
                self._scene_snapshot = snapshot
            elif snapshot.state in ("limited", "stale", "error", "stopped"):
                self._scene_snapshot = None
            if self.live_geometry:
                if snapshot.state != "active":
                    self._live_depth_snapshot = None
                    self._live_depth_epoch += 1
                self._lock.notify_all()
            if self.continuous_preview:
                if snapshot.state == "active" and snapshot.message:
                    self._pending_narration = snapshot
                elif snapshot.state in ("limited", "stale", "error", "stopped"):
                    self._pending_narration = None
        if self.on_scene and snapshot.state in ("active", "limited", "stale"):
            self.on_scene(snapshot, "detection")

    def _capture_loop(self):
        while not self._ready.wait(0.10):
            if self._halt_capture.is_set():
                return
        if self._halt_capture.is_set():
            return
        with self._lock:
            if self._snapshot.state == "error":
                return
        is_live = isinstance(self.source, int)
        cap = None
        recorder = None
        error = None
        try:
            cap = cv2.VideoCapture(self.source if is_live else str(self.source))
            if not cap.isOpened():
                error = "Camera unavailable. Check Windows camera access and try a different camera index." if is_live else "This video could not be opened."
                return
            if is_live:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    error = "This video has no usable frame rate."
                    return
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if math.isfinite(frame_count) and frame_count > 0:
                    self.video_duration = frame_count / fps
                stride = max(1, round(fps * SAMPLE_PERIOD))
            start = monotonic()
            index = 0
            translation = CameraTranslation()
            while not self._halt_capture.is_set():
                if not is_live and self._halt_capture.wait(max(0, start + index / fps - monotonic())):
                    break
                ok, frame = cap.read()
                if not ok:
                    if is_live:
                        error = "The camera stopped returning frames."
                    elif index == 0:
                        error = "This video contains no decodable frames."
                    break
                captured = monotonic()
                seconds = captured - start if is_live else index / fps
                if is_live and self.recording_path is not None:
                    if recorder is None:
                        recorder = CameraRecorder(self.recording_path, frame)
                    recorder.add(frame, seconds)
                if self.continuous_preview:
                    with self._lock:
                        self._display = (index, frame, seconds)
                    if not is_live and index % stride != 0:
                        index += 1
                        continue
                offset = translation.update(frame, seconds=None if is_live and not self.stream_geometry else seconds)
                packet = (index, captured, seconds, frame, offset, translation.motion)
                index += 1
                if not is_live and packet[0] % stride != 0:
                    continue
                with self._lock:
                    if not is_live and not self.realtime_review:
                        # Keep every scheduled review sample while limiting the buffer to one frame.
                        self._lock.wait_for(lambda: self._halt_capture.is_set() or self._latest is None)
                    if self._halt_capture.is_set():
                        break
                    self._latest = packet
                    self._lock.notify_all()
        except (OSError, ValueError, cv2.error) as exc:
            error = f"Capture failed: {exc}"
        finally:
            if cap is not None:
                cap.release()
            if recorder is not None:
                recorder.close()
            with self._lock:
                self._input_error = error
                self._input_done = True
                self._lock.notify_all()

    def _analyze(self):
        try:
            if not self.weights.is_file():
                raise ValueError(f"Missing local YOLO weights: {self.weights.name}")
            if self.depth and isinstance(self.source, int):
                raise ValueError("Review estimated depth using a recorded video.")
            detector_options = {"image_size": REALTIME_IMAGE_SIZE if self.continuous_preview else None}
            if self.prompt_embeddings is not None:
                detector_options["prompt_embeddings"] = self.prompt_embeddings
            detector = YoloDetector(self.weights, **detector_options)
            depth = IndoorDepth(self.depth_model) if self.depth else None
            self._ready.set()
            tracker, narrator = ObjectTracker(), Narrator(self.direction)
            motion_landmarks = MotionLandmarks()
            grouped_narrator = (ReplayNarrator(count_instances=self.live_narration)
                                if (self.realtime_review and self.depth_speech) or self.live_narration else None)
            latest_index, sample, next_sample = -1, 0, 0.0
            is_live = isinstance(self.source, int)
            while not self._stop.is_set():
                with self._lock:
                    self._lock.wait_for(lambda: self._stop.is_set() or self._input_done or (
                        self._latest is not None and self._latest[0] > latest_index
                    ), timeout=0.25)
                    packet = self._latest
                    if packet is not None:
                        self._latest = None
                        self._lock.notify_all()
                    done, error = self._input_done, self._input_error
                if self._stop.is_set():
                    return
                if error:
                    self._publish(Snapshot(state="error", detail=error, sample=sample))
                    return
                if done and (packet is None or packet[0] <= latest_index):
                    last = self.snapshot()
                    if last.state == "active":
                        self._publish(replace(last, state="ended", detail="Video finished."))
                    else:
                        self._publish(Snapshot(state="ended", detail="Video finished.", sample=sample))
                    return
                if packet is None or packet[0] <= latest_index:
                    continue
                latest_index, captured, seconds, frame, offset, motion = packet
                if is_live and seconds < next_sample:
                    continue
                next_sample = seconds + SAMPLE_PERIOD
                sample += 1
                issue = image_issue(frame)
                if issue:
                    tracker.reset()
                    narrator = Narrator(self.direction)
                    motion_landmarks = MotionLandmarks()
                    if grouped_narrator is not None:
                        grouped_narrator = ReplayNarrator(count_instances=self.live_narration)
                    self._publish(Snapshot("limited", issue, sample, captured, seconds, frame=frame,
                                           frame_index=latest_index))
                    continue
                started = monotonic()
                detections = tracker.update(detector.detect(frame), seconds, offset)
                height, width = frame.shape[:2]
                focus = (motion_landmarks.update(detections, width, height, seconds, motion)
                         if not is_live or self.stream_geometry else None)
                if grouped_narrator is not None:
                    speech_candidates = ([item for item in detections if item.label not in SURFACE_REVIEW_LABELS]
                                         if self.live_narration else detections)
                    selected = grouped_narrator.select(speech_candidates, width, seconds, tracker.active_ids,
                                                       ready=self._speech_ready.is_set())
                    selected_ids = tuple(item.track_id for item in selected)
                    announcement = None
                else:
                    announcement = narrator.update(detections, width, seconds, tracker.active_ids)
                    selected = []
                    selected_ids = (announcement.track_id,) if announcement else ()
                requested_depth = self._scene_depth_requested.is_set()
                needs_depth = bool(detections) and (not self.realtime_review or bool(selected_ids) or requested_depth)
                fresh = monotonic() - captured <= STALE_AFTER
                depth_map = depth.predict(frame) if depth is not None and needs_depth and (
                    not self.realtime_review or fresh
                ) else None
                if requested_depth and depth_map is not None:
                    self._scene_depth_requested.clear()
                objects = []
                for item in detections:
                    estimate = estimate_object_depth(depth_map, item, depth.max_depth) if depth_map is not None else None
                    objects.append(Observation(item.track_id, item.label, item.box, sector(item.box, width),
                                               vertical_sector(item.box, height), estimate.meters if estimate else None,
                                               estimate.spread_m if estimate else None, item.score,
                                               item.mask_polygon if self.live_geometry else None,
                                               estimate.status if estimate else None))
                objects = tuple(objects)
                if self._stop.is_set():
                    return
                elapsed = (monotonic() - started) * 1000
                if is_live and monotonic() - captured > STALE_AFTER:
                    tracker.reset()
                    narrator = Narrator(self.direction)
                    if self.live_narration:
                        grouped_narrator = ReplayNarrator(count_instances=True)
                    self._publish(Snapshot("stale", "Analysis is delayed. Live observations are paused.",
                                           sample, captured, seconds, elapsed))
                    continue
                message = announcement.message if announcement else None
                priority = bool(announcement and announcement.label in PRIORITY_LABELS)
                if self.realtime_review and monotonic() - captured > STALE_AFTER:
                    message = None
                    objects = tuple(replace(obj, depth_m=None, depth_spread_m=None) for obj in objects)
                elif grouped_narrator is not None and selected_ids:
                    by_id = {obj.track_id: obj for obj in objects}
                    if self.live_narration:
                        message = live_scene_phrase([by_id[track_id] for track_id in selected_ids], self.direction,
                                                    visible=objects)
                    else:
                        descriptions = [depth_review_phrase(by_id[track_id], width, compact=True)
                                        for track_id in selected_ids]
                        first = ", ".join(descriptions[:-1])
                        phrase = f"{first} and {descriptions[-1]}" if first else descriptions[-1]
                        message = phrase.capitalize() + "."
                    grouped_narrator.remember(selected, seconds)
                    priority = any(item.label in PRIORITY_LABELS for item in selected)
                elif message and self.depth_speech:
                    obj = next(obj for obj in objects if obj.track_id == announcement.track_id)
                    message = depth_review_phrase(obj, width)
                detail = ("Camera active." if is_live else "Playing at normal speed."
                          if self.realtime_review else "Reviewing a local video.")
                self._publish(Snapshot("active", detail, sample, captured, seconds, elapsed, frame, objects,
                                       message, bool(message and priority), selected_ids if message else (),
                                       motion, focus, frame_index=latest_index))
                if self._wait_for_depth_speech and message:
                    with self._lock:
                        self._lock.wait_for(lambda: self._stop.is_set() or self._reviewed_sample >= sample)
        except Exception as exc:
            self._publish(Snapshot(state="error", detail=f"Analysis stopped: {exc}"))
        finally:
            self._halt_capture.set()
            self._ready.set()
            with self._lock:
                self._lock.notify_all()

    def live_depth(self):
        with self._lock:
            snapshot, error = self._live_depth_snapshot, self._live_depth_error
        if snapshot and (self._stop.is_set() or monotonic() - snapshot.captured_at > LIVE_DEPTH_MAX_AGE):
            snapshot = None
        return snapshot, error

    def _analyze_live_depth(self):
        model = None
        seconds = -float("inf")
        try:
            if self.stream_geometry:
                model = IndoorDepth(self.depth_model)
            while True:
                with self._lock:
                    self._lock.wait_for(lambda: self._halt_capture.is_set() or self._input_done or (
                        self._snapshot.state == "active" and self._snapshot.frame is not None
                        and self._snapshot.seconds >= seconds + LIVE_DEPTH_INTERVAL
                    ))
                    if self._halt_capture.is_set() or self._input_done:
                        return
                    snapshot, epoch = self._snapshot, self._live_depth_epoch
                if model is None:
                    model = IndoorDepth(self.depth_model)
                    continue
                seconds = snapshot.seconds
                if monotonic() - snapshot.captured_at > STALE_AFTER:
                    continue
                start = monotonic()
                predicted = model.predict(snapshot.frame)
                height, width = predicted.shape
                stride = max(1, round(width / 32))
                ys, xs = np.mgrid[stride // 2:height:stride, stride // 2:width:stride]
                z = predicted[ys, xs]
                good = np.isfinite(z) & (z >= 0.15) & (z <= min(8.0, model.max_depth))
                x_samples, y_samples = xs[good], ys[good]
                depth_samples = tuple((int(x), int(y), float(meters)) for x, y, meters in zip(x_samples, y_samples, z[good]))
                mask_coverage = np.zeros(predicted.shape, dtype=np.uint8)
                objects = []
                for item in snapshot.objects:
                    if item.mask_polygon is not None:
                        cv2.fillPoly(mask_coverage, [np.asarray(item.mask_polygon, dtype=np.int32)], 1)
                    estimate = estimate_object_depth(predicted, item, model.max_depth)
                    objects.append(replace(item, depth_m=estimate.meters, depth_spread_m=estimate.spread_m,
                                           depth_status=estimate.status))
                unclassified = tuple(np.flatnonzero(mask_coverage[y_samples, x_samples] == 0).tolist())
                result = None
                with self._lock:
                    if (not self._halt_capture.is_set() and epoch == self._live_depth_epoch
                            and monotonic() - snapshot.captured_at <= LIVE_DEPTH_MAX_AGE):
                        result = replace(
                            snapshot, processing_ms=snapshot.processing_ms + (monotonic() - start) * 1000,
                            objects=tuple(objects), message=None, message_track_ids=(), depth_samples=depth_samples,
                            unclassified_depth_indices=unclassified)
                        self._live_depth_snapshot = result
                if result is not None and self.on_scene:
                    self.on_scene(result, "depth")
        except (ImportError, OSError, RuntimeError, ValueError, cv2.error) as exc:
            with self._lock:
                self._live_depth_error = str(exc)

def object_phrase(label, count):
    if label == "hanging clothes":
        return "hanging clothes" if count == 1 else f"{count} groups of hanging clothes"
    unchanged = {"sheep", "scissors", "skis"}
    if label in unchanged:
        return f"{count} {label}" if count > 1 else label
    if count == 1:
        article = "an" if label[0] in "aeiou" else "a"
        return f"{article} {label}"
    if label == "person":
        return f"{count} people"
    if label == "child":
        return f"{count} children"
    if label.endswith(("s", "sh", "ch", "x")):
        return f"{count} {label}es"
    return f"{count} {label}s"


def live_scene_phrase(objects, reference, *, visible=None):
    def group(obj):
        return obj.label, None if reference == "none" else obj.sector

    selected = dict.fromkeys(group(obj) for obj in objects)
    counts = Counter(group(obj) for obj in (objects if visible is None else visible))
    locations = {"left": "on the left", "center": "in the center", "right": "on the right"}
    if reference == "forward":
        locations = {"left": "to your left", "center": "ahead of you", "right": "to your right"}
    descriptions = []
    for label, side in selected:
        count = counts[label, side]
        name = (label if count == 1 else object_phrase(label, count)).capitalize()
        descriptions.append(f"{name} {locations[side]}" if side is not None else name)
    if reference == "camera":
        descriptions[0] += " of the camera view"
    return ". ".join(descriptions) + "."


def depth_review_phrase(obj, width, compact=False):
    horizontal = "center"
    if obj.sector != "center":
        position = (obj.box[0] + obj.box[2]) / (2 * width)
        horizontal = f"slightly {obj.sector}" if 1 / 6 <= position <= 5 / 6 else obj.sector
    elevation = {"upper": " and high", "lower": " and low"}.get(obj.vertical, "")
    if compact:
        vertical = {"upper": " high", "lower": " low"}.get(obj.vertical, "")
        location = f"{horizontal}{vertical}"
    else:
        location = f"{horizontal}{elevation} in the camera view"
    if obj.depth_m is None:
        if compact:
            return f"{obj.label} {location}, depth unknown"
        estimate = "Depth unknown."
    else:
        rounded = max(0.5, math.floor(obj.depth_m * 2 + 0.5) / 2)
        unit = "meter" if rounded == 1 else "meters"
        if compact:
            return f"{obj.label} {location} about {rounded:g} {unit}"
        estimate = f"Estimated depth, about {rounded:g} {unit}."
    return f"{obj.label.capitalize()}, {location}. {estimate}"


def scene_description(snapshot, direction):
    if snapshot.state != "active":
        return snapshot.detail
    if not snapshot.objects:
        return "I don't have any confirmed object information right now."
    labels = Counter(obj.label for obj in snapshot.objects)
    descriptions = [object_phrase(label, count) for label, count in labels.most_common(4)]
    objects = ", ".join(descriptions[:-1]) + " and " + descriptions[-1] if len(descriptions) > 1 else descriptions[0]
    description = f"I can see {objects}."
    if direction != "none":
        obj = snapshot.objects[0]
        phrase = f"{obj.image_region} of the camera view"
        if direction == "forward":
            phrase = {"left": "to your left", "center": "ahead of you", "right": "to your right"}[obj.sector]
        description += f" {obj.label.capitalize()}, {phrase}."
    return description
