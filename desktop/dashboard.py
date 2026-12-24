"""Local browser dashboard for Drishti capture and replay."""

import argparse
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
from threading import Lock
from time import monotonic, sleep
from urllib.parse import parse_qs, unquote, urlsplit
from urllib.request import urlopen
from uuid import uuid4
import webbrowser

import cv2

from prototype.scene_context import CameraIntrinsics

from .dashboard_run import DashboardRun
from .session import LIVE_DEPTH_MAX_AGE, ROOT


STATIC = Path(__file__).with_name("dashboard_ui")
CLIPS = ROOT / "clips"
RUNS = ROOT / "runs" / "dashboard"
EXTENSIONS = {".mp4", ".m4v", ".avi", ".mov", ".mkv", ".webm"}
SAMPLE = "indoor-forward/03-living-room-to-doorway.mp4"
UPLOAD_LIMIT = 512 * 1024 ** 2
STATIC_TYPES = {"/": ("index.html", "text/html"), "/dashboard.css": ("dashboard.css", "text/css"),
                "/dashboard.js": ("dashboard.js", "text/javascript")}
DOWNLOADS = {"events.jsonl", "summary.json", "recording.mp4", "recording-frames.jsonl"}
RUN_ID = re.compile(r"^[a-f0-9]{32}$")


class Dashboard:
    def __init__(self, calibration=None):
        self.calibration = calibration
        self.run = None
        self.lock = Lock()
        self.jpeg = None

    def videos(self):
        rows = [{"id": file.relative_to(CLIPS).as_posix(), "name": file.stem.replace("-", " "),
                 "folder": file.parent.relative_to(CLIPS).as_posix()}
                for file in sorted(CLIPS.rglob("*")) if file.is_file() and file.suffix.lower() in EXTENSIONS]
        if RUNS.is_dir():
            for file in sorted(RUNS.glob("*/recording.mp4"), reverse=True):
                if (file.parent / "summary.json").is_file() and file.stat().st_size > 0:
                    stamp = file.stat().st_mtime
                    rows.append({"id": f"recordings/{file.parent.name}",
                                 "name": f"Camera recording · {datetime.fromtimestamp(stamp):%d %b %H:%M} · {file.parent.name[:5]}",
                                 "folder": "recordings"})
        return {"videos": rows, "default": SAMPLE if (CLIPS / SAMPLE).is_file() else None}

    def start(self, body):
        mode = body.get("mode")
        if mode == "camera":
            source = body.get("camera", 0)
            if type(source) is not int or not 0 <= source <= 99:
                raise ValueError("Choose a camera index from 0 to 99.")
        elif mode == "replay":
            selected = body.get("video")
            if type(selected) is not str:
                raise ValueError("Choose a video to replay.")
            if selected.startswith("recordings/") and RUN_ID.fullmatch(selected.split("/", 1)[1]):
                folder = RUNS / selected.split("/", 1)[1]
                source = folder / "recording.mp4"
                if not (folder / "summary.json").is_file():
                    raise ValueError("Stop the camera recording before replaying it.")
                if not source.resolve().is_relative_to(RUNS.resolve()):
                    raise ValueError("Choose a dashboard recording.")
            else:
                source = (CLIPS / selected).resolve()
                if not source.is_relative_to(CLIPS.resolve()):
                    raise ValueError("Choose a video in the local clips library.")
            if source.suffix.lower() not in EXTENSIONS or not source.is_file():
                raise ValueError("That local video is unavailable.")
        else:
            raise ValueError("Select Camera or Replay.")
        with self.lock:
            if self.run and not self.run.closed:
                raise ValueError("Stop the current run before starting another.")
            run = DashboardRun(RUNS, source, record=mode == "camera" and body.get("record") is True,
                               ai=body.get("ai") is True, intrinsics=self.calibration if mode == "camera" else None)
            self.run = run
            self.jpeg = None
            run.start()
        return {"id": run.id}

    def image(self, run_id, kind, requested_sample=None):
        with self.lock:
            run = self.run
            if run is None or run.id != run_id:
                return None
            if kind == "evidence":
                with run.lock:
                    image = run.geometry_frame
                    if run.geometry is None or image is None or (
                        monotonic() - run.geometry[1] > LIVE_DEPTH_MAX_AGE and run.session.snapshot().state != "ended"
                    ):
                        return None
                    index = run.geometry[0]["sample"]
                    if requested_sample != str(index):
                        return None
                    objects = run.geometry[0]["objects"]
            else:
                packet = run.session.playback_frame()
                if packet is None:
                    return None
                index, image, _ = packet
            key = (run_id, kind, index)
            if self.jpeg is not None and self.jpeg[0] == key:
                return self.jpeg[1]
        if kind == "evidence":
            image = image.copy()
            for item in objects:
                x1, y1, x2, y2 = item["box_px"]
                color = (114, 215, 156)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                value = item["camera_range_m"]
                label = f'{item["label"]} #{item["track_id"]}'
                if value is not None:
                    label += f"  {value:.1f} m"
                baseline = max(18, y1 - 4)
                cv2.putText(image, label, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 32, 27), 3,
                            cv2.LINE_AA)
                cv2.putText(image, label, (x1, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        height, width = image.shape[:2]
        if width > 960:
            image = cv2.resize(image, (960, max(1, round(height * 960 / width))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        result = encoded.tobytes()
        with self.lock:
            self.jpeg = (key, result)
        return result


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, port, dashboard):
        super().__init__(("127.0.0.1", port), Handler)
        self.dashboard = dashboard
        self.authority = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.authority}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def allowed_host(self):
        return self.headers.get("Host") == self.server.authority

    def reply(self, data, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
                                                   "frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def json_reply(self, value, status=200):
        self.reply(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                   "application/json; charset=utf-8", status)

    def do_GET(self):
        if not self.allowed_host():
            self.json_reply({"error": "Use the dashboard address shown in the launcher."}, 403)
            return
        url = urlsplit(self.path)
        dashboard = self.server.dashboard
        if url.path in STATIC_TYPES:
            name, content_type = STATIC_TYPES[url.path]
            self.reply((STATIC / name).read_bytes(), content_type + "; charset=utf-8")
        elif url.path == "/api/health":
            self.json_reply({"app": "drishti-dashboard"})
        elif url.path == "/api/videos":
            self.json_reply(dashboard.videos())
        elif url.path == "/api/state":
            run = dashboard.run
            self.json_reply(run.state() if run else {"state": "idle", "can_start": True})
        elif url.path in ("/api/preview.jpg", "/api/evidence.jpg"):
            params = parse_qs(url.query)
            data = dashboard.image(params.get("run", [""])[0], "evidence" if "evidence" in url.path else "preview",
                                   params.get("sample", [None])[0])
            if data is None:
                self.reply(b"", "image/jpeg", 204)
            else:
                self.reply(data, "image/jpeg")
        elif url.path.startswith("/download/"):
            self.download(url.path)
        else:
            self.json_reply({"error": "Page unavailable."}, 404)

    def download(self, url):
        parts = url.split("/")
        if len(parts) == 4 and RUN_ID.fullmatch(parts[2]) and parts[3] in DOWNLOADS:
            folder = RUNS / parts[2]
            file = folder / parts[3]
            if (folder / "summary.json").is_file() and file.is_file() and file.resolve().is_relative_to(RUNS.resolve()):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{file.name}"')
                self.send_header("Content-Length", str(file.stat().st_size))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                with file.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile)
                return
        self.json_reply({"error": "This file will be available after the run stops."}, 404)

    def do_POST(self):
        if not self.allowed_host() or self.headers.get("Origin") != self.server.origin:
            self.json_reply({"error": "Open this control from the local dashboard."}, 403)
            return
        dashboard = self.server.dashboard
        try:
            if self.path == "/api/import":
                self.import_video()
                return
            if self.headers.get_content_type() != "application/json":
                raise ValueError("The request must contain JSON.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 8192:
                raise ValueError("The request is too large or empty.")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object.")
            if self.path == "/api/start":
                self.json_reply(dashboard.start(body))
                return
            run = dashboard.run
            if run is None or body.get("run") != run.id:
                raise ValueError("This action belongs to a different run.")
            if self.path == "/api/stop":
                run.stop()
                self.json_reply({"stopping": True})
            elif self.path == "/api/speech-start":
                run.speech_started(str(body.get("message_id", "")))
                self.json_reply({"ok": True})
            elif self.path == "/api/range-check":
                measured = body.get("measured_m")
                track_id = body.get("track_id")
                sample = body.get("sample")
                if type(measured) not in (float, int) or not 0.1 <= measured <= 30 or (
                    type(track_id) is not int or type(sample) is not int
                ):
                    raise ValueError("Choose an object and enter a distance from 0.1 to 30 meters.")
                self.json_reply(run.range_check(track_id, measured, sample))
            else:
                self.json_reply({"error": "Unknown dashboard action."}, 404)
        except (ValueError, OSError) as error:
            self.json_reply({"error": str(error)}, 400)

    def import_video(self):
        if self.headers.get_content_type() != "application/octet-stream":
            raise ValueError("Select a local video file.")
        remaining = int(self.headers.get("Content-Length", "0"))
        if not 1 <= remaining <= UPLOAD_LIMIT:
            raise ValueError("Select a video smaller than 512 MB.")
        name = unquote(self.headers.get("X-Clip-Name", ""))
        suffix = Path(name).suffix.lower()
        if suffix not in EXTENSIONS:
            raise ValueError("Choose an MP4, MOV, AVI, MKV, M4V or WebM file.")
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(name).stem).strip("-")[:56] or "video"
        imports = CLIPS / "dashboard-imports"
        imports.mkdir(parents=True, exist_ok=True)
        result = imports / f"{stem}-{uuid4().hex[:8]}{suffix}"
        partial = result.with_suffix(".partial")
        try:
            with partial.open("xb") as output:
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1024 ** 2))
                    if not chunk:
                        raise ValueError("The file transfer ended early.")
                    output.write(chunk)
                    remaining -= len(chunk)
            partial.replace(result)
        finally:
            partial.unlink(missing_ok=True)
        self.json_reply({"id": result.relative_to(CLIPS).as_posix()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the dashboard in the default browser.")
    parser.add_argument("--camera-calibration", type=Path, help="Local camera intrinsics for the capture resolution.")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_OFFLINE", "True")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    try:
        calibration = CameraIntrinsics.read(args.camera_calibration) if args.camera_calibration else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    dashboard = Dashboard(calibration)
    try:
        server = DashboardServer(args.port, dashboard)
    except OSError as error:
        origin = f"http://127.0.0.1:{args.port}"
        if args.open and not args.camera_calibration:
            try:
                with urlopen(f"{origin}/api/health", timeout=1) as response:
                    if json.load(response).get("app") == "drishti-dashboard":
                        webbrowser.open(origin)
                        return 0
            except (OSError, ValueError):
                pass
        parser.exit(1, f"Could not open the local dashboard: {error}\n")
    print(f"Drishti dashboard  {server.origin}", flush=True)
    if args.open:
        webbrowser.open(server.origin)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if dashboard.run and not dashboard.run.closed:
            dashboard.run.stop()
            deadline = monotonic() + 5
            while not dashboard.run.closed and monotonic() < deadline:
                sleep(0.05)
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
