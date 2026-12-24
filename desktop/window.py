from concurrent.futures import Future
from dataclasses import asdict, replace
import json
import tkinter as tk
import os
from pathlib import Path
import sys
from threading import Thread
from time import monotonic
from tkinter import filedialog, ttk

import cv2
from PIL import Image, ImageTk

from prototype.depth import BASE_MODEL_DIRECTORY, MODEL_DIRECTORY, MODEL_FILES
from prototype.live_scene import SURFACE_REVIEW_LABELS, build_live_scene
from prototype.view_motion import describe_view_motion
from .ai_scene import narrate_snapshot
from .live_dashboard import LiveDashboard
from .session import ROOT, STALE_AFTER, Session, Snapshot, depth_review_phrase, scene_description
from .speech import RecentSpeech, Speech


REFERENCE_LABELS = {
    "Names only": "none",
    "Relative to camera": "camera",
    "Forward torso mount": "forward",
}
STOPPED = Snapshot("stopped", "Ready. Start the camera or open a recorded video.")
INDOOR_WEIGHTS = ROOT / "models" / "yoloe-26s-seg.pt"
INDOOR_DEPTH = ROOT / "models" / BASE_MODEL_DIRECTORY
SAMPLE_VIDEO = ROOT / "clips" / "indoor-living-room.mp4"
BACKGROUND = "#111b27"
PANEL = "#192736"
SURFACE = "#223447"
PREVIEW = "#0b131e"
TEXT = "#edf5fb"
MUTED = "#a7bbcc"
ACCENT = "#66e2bf"
FOCUS = "#baf7e4"


class DesktopWindow:
    def __init__(self, root, source, args):
        self.root = root
        self.args = args
        self.session = None
        self.source = source
        self.last_state = None
        self.last_render = None
        self.last_table = None
        self.last_message = None
        self.controls_state = None
        self.photo = None
        self.speech = Speech()
        self.recent_speech = RecentSpeech(self.speech, STALE_AFTER)
        self.enabled = tk.BooleanVar(value=args.speak)
        launcher = isinstance(source, int) and args.weights is None and args.depth_model is None
        small_depth_available = all((ROOT / "models" / MODEL_DIRECTORY / filename).is_file()
                                    for filename in MODEL_FILES)
        self.depth = tk.BooleanVar(value=args.depth or (launcher and small_depth_available))
        self.video_mode = tk.StringVar(value="play" if args.real_time or launcher else "inspect")
        self.indoor_models_available = (
            args.weights is None and args.depth_model is None and INDOOR_WEIGHTS.is_file()
            and INDOOR_WEIGHTS.with_suffix(".npz").is_file()
            and all((INDOOR_DEPTH / filename).is_file() for filename in MODEL_FILES)
        )
        self.indoor_models = tk.BooleanVar(value=launcher and self.indoor_models_available)
        self.camera = tk.StringVar(value=str(source if isinstance(source, int) else 0))
        reference = next(label for label, value in REFERENCE_LABELS.items() if value == args.direction_reference)
        self.reference = tk.StringVar(value=reference)
        self.status = tk.StringVar(value=STOPPED.detail)
        self.state_label = tk.StringVar(value="Ready")
        self.file_name = tk.StringVar(value="No source open")
        self.video_time = tk.StringVar(value="")
        self.motion_label = tk.StringVar(value="")
        self.progress = tk.DoubleVar(value=0)
        self.detections_label = tk.StringVar(value="No detections yet")
        self.observation = tk.StringVar(value="Waiting for a source.")
        self.audio_status = tk.StringVar(value=self.speech.error or "")
        self.ai_enabled = tk.BooleanVar(value=args.ai_scene)
        self.ai_status = tk.StringVar(value="")
        self.ai_job = None
        self.ai_request = None
        self.ai_session = None
        self.ai_seconds = -float("inf")
        self.ai_speaking = False
        self.ai_caption_until = 0.0
        self.last_scene = None
        self.live_scene = None
        self.live_scene_key = None
        self.inventory_window = None
        self._build()
        self._refresh_controls()
        root.after(70, self._refresh)

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BACKGROUND, foreground=TEXT,
                        bordercolor=SURFACE, focuscolor=FOCUS)
        style.configure("TLabel", background=BACKGROUND, foreground=TEXT)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED)
        style.configure("CardTitle.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 13, "bold"))
        style.configure("Status.TLabel", background=SURFACE, foreground=ACCENT, padding=(10, 5))
        style.configure("TButton", padding=(13, 8), background=SURFACE, foreground=TEXT, relief="flat")
        style.map("TButton", background=[("disabled", BACKGROUND), ("pressed", PANEL), ("active", "#30485f")],
                  foreground=[("disabled", MUTED)])
        style.configure("Primary.TButton", background=ACCENT, foreground=PREVIEW, font=("Segoe UI", 10, "bold"))
        style.map("Primary.TButton", background=[("disabled", SURFACE), ("pressed", "#48b89d"), ("active", "#a0f2dc")],
                  foreground=[("disabled", MUTED)])
        for control in ("TCheckbutton", "TRadiobutton"):
            style.configure(control, background=PANEL, foreground=TEXT, indicatorbackground=SURFACE,
                            indicatormargin=(0, 0, 5, 0), padding=4)
            style.map(control, background=[("active", SURFACE)], foreground=[("disabled", MUTED)],
                      indicatorbackground=[("selected", ACCENT), ("!selected", SURFACE)])
        style.configure("TEntry", fieldbackground=SURFACE, foreground=TEXT, insertcolor=TEXT)
        style.configure("TCombobox", fieldbackground=SURFACE, foreground=TEXT, arrowcolor=TEXT, background=SURFACE)
        style.map("TCombobox", fieldbackground=[("readonly", SURFACE)], foreground=[("readonly", TEXT)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        style.configure("Treeview", fieldbackground=PANEL, background=PANEL, foreground=TEXT,
                        rowheight=30, borderwidth=0)
        style.map("Treeview", background=[("selected", "#31596a")], foreground=[("selected", TEXT)])
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), background=SURFACE,
                        foreground=TEXT, padding=(6, 7), relief="flat")
        style.map("Treeview.Heading", background=[("active", SURFACE)])
        style.configure("Vertical.TScrollbar", background=SURFACE, troughcolor=PANEL, arrowcolor=TEXT,
                        bordercolor=PANEL, lightcolor=SURFACE, darkcolor=SURFACE, relief="flat")
        style.configure("TNotebook", background=PANEL, borderwidth=0)
        style.configure("TNotebook.Tab", background=SURFACE, foreground=TEXT, padding=(10, 6))
        style.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", PREVIEW)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=SURFACE, borderwidth=0,
                        lightcolor=ACCENT, darkcolor=ACCENT, thickness=4)

    def _build(self):
        root = self.root
        root.title("Drishti Desktop")
        root.geometry("1280x760" if self.args.live_geometry else "1120x720")
        root.minsize(*(1020, 600) if self.args.live_geometry else (850, 575))
        root.configure(background=BACKGROUND)
        self._style()
        pane = ttk.Frame(root, padding=(22, 16))
        pane.pack(fill="both", expand=True)
        pane.columnconfigure(0, weight=1)
        pane.rowconfigure(4, weight=1)
        header = ttk.Frame(pane)
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="Drishti", font=("Segoe UI", 27, "bold")).pack(side="left")
        ttk.Label(header, textvariable=self.state_label, style="Status.TLabel").pack(side="right")
        actions = ttk.Frame(pane)
        actions.grid(row=1, column=0, sticky="ew", pady=(10, 12))
        self.open_button = ttk.Button(actions, text="Open video…", style="Primary.TButton", command=self.open_video)
        self.open_button.pack(side="left", padx=(0, 7))
        if SAMPLE_VIDEO.is_file():
            self.sample_button = ttk.Button(actions, text="Try sample", command=lambda: self._start(SAMPLE_VIDEO))
            self.sample_button.pack(side="left", padx=(0, 7))
        self.start_button = ttk.Button(actions, text="Start camera", command=self.start_camera)
        self.start_button.pack(side="left", padx=(0, 7))
        self.replay_button = ttk.Button(actions, text="Replay", command=self.replay)
        self.replay_button.pack(side="left", padx=(0, 7))
        self.stop_button = ttk.Button(actions, text="Stop", command=self.stop)
        self.stop_button.pack(side="left")
        self.settings_button = ttk.Button(actions, text="Camera settings", command=self.toggle_settings)
        self.settings_button.pack(side="right")
        self.voice_button = ttk.Button(actions, command=self.toggle_speech)
        self.voice_button.pack(side="right", padx=(0, 7))
        self._voice_label()

        options = ttk.Frame(pane, style="Panel.TFrame", padding=(10, 5))
        options.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        ttk.Label(options, text="Video mode", style="Panel.TLabel", font=("Segoe UI", 10, "bold")).pack(side="left")
        self.play_mode = ttk.Radiobutton(options, text="Normal speed", value="play", variable=self.video_mode)
        self.play_mode.pack(side="left", padx=(9, 0))
        self.inspect_mode = ttk.Radiobutton(options, text="Detailed review", value="inspect", variable=self.video_mode)
        self.inspect_mode.pack(side="left", padx=(5, 12))
        self.depth_check = ttk.Checkbutton(options, text="Estimate distance", variable=self.depth)
        self.depth_check.pack(side="left")
        if self.indoor_models_available:
            self.indoor_models_check = ttk.Checkbutton(options, text="Indoor model", variable=self.indoor_models)
            self.indoor_models_check.pack(side="left", padx=(9, 0))
        self.ai_check = ttk.Checkbutton(options, text="AI scene summaries", variable=self.ai_enabled,
                                        command=self._configure_ai)
        self.ai_check.pack(side="left", padx=(9, 0))

        self.settings = ttk.Frame(pane, style="Panel.TFrame", padding=(12, 9))
        ttk.Label(self.settings, text="Camera number", style="Panel.TLabel").pack(side="left")
        self.camera_entry = ttk.Entry(self.settings, textvariable=self.camera, width=4)
        self.camera_entry.pack(side="left", padx=(7, 14))
        ttk.Label(self.settings, text="Direction reference", style="Panel.TLabel").pack(side="left")
        self.direction_box = ttk.Combobox(self.settings, state="readonly", width=22,
                                          textvariable=self.reference, values=tuple(REFERENCE_LABELS))
        self.direction_box.pack(side="left", padx=(7, 0))

        self.content = ttk.Frame(pane)
        self.content.grid(row=4, column=0, sticky="nsew")
        self.content.columnconfigure(0, weight=1, minsize=360)
        self.content.columnconfigure(1, minsize=337)
        self.content.rowconfigure(0, weight=1)

        preview = ttk.Frame(self.content, style="Panel.TFrame", padding=10)
        preview.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        source = ttk.Frame(preview, style="Panel.TFrame")
        source.pack(fill="x", pady=(0, 8))
        ttk.Label(source, textvariable=self.file_name, style="Panel.TLabel",
                  font=("Segoe UI", 10, "bold")).pack(side="left", fill="x", expand=True)
        ttk.Label(source, textvariable=self.video_time, style="PanelMuted.TLabel").pack(side="right", padx=(8, 0))
        self.picture = tk.Canvas(preview, background=PREVIEW, highlightthickness=0, width=1, height=1)
        self.picture.pack(fill="both", expand=True)
        self.preview_image = self.picture.create_image(0, 0)
        self.preview_label = self.picture.create_text(0, 0, text="Video or camera preview", fill=MUTED,
                                                       font=("Segoe UI", 13), justify="center")
        ttk.Progressbar(preview, variable=self.progress, maximum=1).pack(fill="x", pady=(8, 0))
        ttk.Label(preview, textvariable=self.motion_label, style="PanelMuted.TLabel", wraplength=340).pack(anchor="w")

        right = ttk.Frame(self.content, style="Panel.TFrame", padding=11)
        right.grid(row=0, column=1, sticky="nsew")
        self.right_title = ttk.Label(right, text="Detections", style="CardTitle.TLabel")
        self.right_title.pack(anchor="w")
        self.right_count = ttk.Label(right, textvariable=self.detections_label, style="PanelMuted.TLabel")
        self.right_count.pack(anchor="w", pady=(1, 8))
        self.table_help = ttk.Label(right, text="Double-click an object to describe it", style="PanelMuted.TLabel")
        self.table_help.pack(side="bottom", anchor="w", pady=(8, 0))
        self.full_scene_button = ttk.Button(right, text="Full scene  ·  F4", command=lambda: self.describe_scene(full=True))
        self.full_scene_button.pack(side="bottom", anchor="w", pady=(8, 0))
        table_area = self.table_area = ttk.Frame(right, style="Panel.TFrame")
        table_area.pack(fill="both", expand=True)
        self.table = ttk.Treeview(table_area, columns=("object", "view", "depth"), show="headings", height=5,
                                  selectmode="browse")
        for column, heading, width in (
            ("object", "Object", 126), ("view", "Camera view", 96), ("depth", "Est. depth", 77)
        ):
            self.table.heading(column, text=heading)
            self.table.column(column, width=width, minwidth=55, anchor="e" if column == "depth" else "w")
        scrollbar = ttk.Scrollbar(table_area, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<Double-1>", self._describe_row)
        self.table.bind("<Return>", lambda _: self.describe())
        self.live_dashboard = LiveDashboard(right) if self.args.live_geometry else None

        narration = ttk.Frame(pane, style="Panel.TFrame", padding=(12, 9))
        narration.grid(row=5, column=0, sticky="ew", pady=(10, 0))
        self.describe_button = ttk.Button(narration, text="Describe  ·  F2", command=self.describe)
        self.describe_button.pack(side="right", padx=(12, 0))
        self.scene_button = ttk.Button(narration, text="AI scene  ·  F3", command=self.describe_scene)
        self.scene_button.pack(side="right", padx=(7, 0))
        self.save_scene_button = ttk.Button(narration, text="Save scene", command=self.save_scene, state="disabled")
        self.save_scene_button.pack(side="right")
        transcript = ttk.Frame(narration, style="Panel.TFrame")
        transcript.pack(side="left", fill="x", expand=True)
        ttk.Label(transcript, text="Narration", style="PanelMuted.TLabel").pack(anchor="w")
        self.ai_status_label = ttk.Label(transcript, textvariable=self.ai_status, style="PanelMuted.TLabel")
        phrase = ttk.Label(transcript, textvariable=self.observation, style="Panel.TLabel", font=("Segoe UI", 12))
        phrase.pack(anchor="w", fill="x")
        def wrap_transcript(event):
            phrase.configure(wraplength=event.width)
            self.ai_status_label.configure(wraplength=event.width)

        transcript.bind("<Configure>", wrap_transcript)

        footer = ttk.Frame(pane)
        footer.grid(row=6, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(footer, textvariable=self.status, style="Muted.TLabel", wraplength=525).pack(side="left")
        ttk.Label(footer, text="Ctrl+O  Open    ·    Esc  Stop", style="Muted.TLabel").pack(side="right")
        self.audio_error_label = ttk.Label(pane, textvariable=self.audio_status, style="Muted.TLabel", wraplength=700)
        if self.speech.error:
            self.audio_error_label.grid(row=7, column=0, sticky="w")
        root.bind("<Control-Return>", lambda _: self.start_camera())
        root.bind("<Control-o>", lambda _: self.open_video())
        root.bind("<F2>", lambda _: self.describe())
        root.bind("<F3>", lambda _: self.describe_scene())
        root.bind("<F4>", lambda _: self.describe_scene(full=True))
        root.bind("<Control-s>", lambda _: self.save_scene())
        root.bind("<Escape>", lambda _: self.stop())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.open_button.focus_set()
        if isinstance(self.source, Path):
            root.after(0, lambda: self._start(self.source))
        elif self.args.live_narration:
            self.start_button.focus_set()
            root.after(0, self.start_camera)

    def toggle_settings(self):
        if self.settings.winfo_manager():
            self.settings.grid_remove()
            self.settings_button.focus_set()
        else:
            self.settings.grid(row=3, column=0, sticky="ew", pady=(0, 10))
            self.camera_entry.focus_set()

    def _start(self, source):
        if self.session and not self.session.finished:
            self.status.set("Waiting for the previous session to stop.")
            return
        self.source = source
        self.recent_speech.clear()
        self.speech.stop()
        video = isinstance(source, Path)
        name = source.name if video else f"Camera {source}"
        self.file_name.set(name if len(name) <= 39 else name[:36] + "…")
        self.observation.set("Waiting for the first observations.")
        self._reset_ai()
        self.last_state = self.last_render = self.last_table = self.last_message = None
        indoor = video and self.indoor_models.get()
        live_narration = not video and self.args.live_narration
        live_geometry = live_narration and self.args.live_geometry
        realtime = video and self.video_mode.get() == "play"
        depth = video and self.depth.get()
        weights = INDOOR_WEIGHTS if indoor else self.args.weights
        depth_model = None
        if depth or live_geometry:
            depth_model = self.args.depth_model
            if indoor:
                depth_model = ROOT / "models" / MODEL_DIRECTORY if realtime else INDOOR_DEPTH
        self.session = Session(source, direction=REFERENCE_LABELS[self.reference.get()],
                               depth=depth, weights=weights, depth_speech=depth,
                               wait_for_depth_speech=True, realtime_review=realtime,
                               depth_model=depth_model, live_narration=live_narration, live_geometry=live_geometry)
        if self.live_dashboard:
            self._show_live_dashboard(live_geometry)
            if live_geometry and self.session.prompt_embeddings is not None:
                profile = self.session.prompt_embeddings.name
                if profile == "yoloe-26s-mixed.npz":
                    self.file_name.set(f"{name}  ·  Indoor and outdoor coverage")
        self.recent_speech.interrupt_priority = not (self.session.depth_speech or live_narration)
        self.session.start()
        self._refresh_controls()

    def start_camera(self):
        try:
            index = int(self.camera.get())
            if index < 0:
                raise ValueError
        except ValueError:
            self.status.set("Enter a nonnegative camera index, such as 0.")
            return
        self._start(index)

    def open_video(self):
        if self.session and not self.session.finished:
            return
        filename = filedialog.askopenfilename(
            parent=self.root, title="Open a local video",
            initialdir=str(self.source.parent if isinstance(self.source, Path) else ROOT / "clips"),
            filetypes=(("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*"))
        )
        if filename:
            self._start(Path(filename))

    def replay(self):
        if isinstance(self.source, Path):
            self._start(self.source)

    def _configure_ai(self):
        if self.ai_enabled.get():
            self.depth.set(True)

    def _set_ai_status(self, text):
        self.ai_status.set(text)
        if text:
            self.ai_status_label.pack(anchor="w", fill="x")
        else:
            self.ai_status_label.pack_forget()

    def _reset_ai(self):
        self.ai_session = None
        self.ai_request = None
        self.ai_seconds = -float("inf")
        self.ai_speaking = False
        self.ai_caption_until = 0.0
        self.last_scene = None
        self.live_scene = None
        self.live_scene_key = None
        self._close_inventory()
        self._set_ai_status("")
        self.save_scene_button.configure(state="disabled")

    def describe_scene(self, *, full=False):
        if not self.session or not isinstance(self.source, Path):
            self._set_ai_status("Open a recorded video to describe the scene.")
            return
        if self.ai_job or self.ai_request:
            return
        snapshot = self.session.scene_snapshot(current_only=True)
        if (self.session.depth and not self.session.finished
                and (snapshot is None or all(obj.depth_m is None for obj in snapshot.objects))):
            self.ai_request = (full, monotonic() + 2.5, self.session.snapshot().sample)
            self.session.request_scene_depth()
            self._set_ai_status("Measuring the current view…")
            return
        if snapshot is None:
            self._set_ai_status("Waiting for visible objects in the recording.")
            return
        self._start_scene(snapshot, full=full)

    def _start_scene(self, snapshot, *, full=False):
        if self.ai_job is not None:
            return
        self.ai_session = self.session
        self.ai_seconds = snapshot.seconds
        self.ai_job = Future()
        self.scene_button.configure(state="disabled")
        self.full_scene_button.configure(state="disabled")
        self._set_ai_status(f"Analyzing the scene at {format_time(snapshot.seconds)}…")
        self.recent_speech.clear()
        self.speech.stop()
        Thread(target=self._build_scene, name="Drishti scene narration", daemon=True,
               args=(self.ai_job, snapshot, self.args.camera_calibration, self.enabled.get(), full)).start()

    @staticmethod
    def _build_scene(job, snapshot, calibration, voice, full):
        try:
            job.set_result(narrate_snapshot(snapshot, calibration, voice=voice, full=full))
        except Exception as exc:
            job.set_exception(exc)

    def _refresh_scene(self, snapshot):
        if self.ai_speaking and self.speech.is_idle():
            self.ai_speaking = False
        if self.ai_job is not None and self.ai_job.done():
            job = self.ai_job
            self.ai_job = None
            self.scene_button.configure(state="normal")
            self.full_scene_button.configure(state="normal")
            if self.ai_session is self.session and snapshot.state in ("active", "ended"):
                try:
                    result = job.result()
                except Exception as exc:
                    self._set_ai_status(f"Scene description failed. {exc}")
                else:
                    self.last_scene = result
                    self.save_scene_button.configure(state="normal")
                    time = format_time(result.seconds)
                    self.observation.set("Full scene in the description window." if result.full else result.text)
                    if result.full:
                        self._show_inventory(result, time)
                    self.ai_caption_until = monotonic() + 5
                    self._set_ai_status(f"Scene at {time}" + (f" · {result.status}" if result.status else ""))
                    if self.enabled.get():
                        self.ai_speaking = True
                        if result.audio is None or not self.speech.play_wav(result.audio):
                            self.speech.say(f"At {int(result.seconds)} seconds. {result.text}")
        if self.ai_request is not None:
            full, deadline, requested_sample = self.ai_request
            scene = self.session.scene_snapshot()
            available = (scene is not None and scene.sample >= requested_sample
                         and any(obj.depth_m is not None for obj in scene.objects))
            if available or monotonic() >= deadline or snapshot.state in ("ended", "stopped", "error"):
                self.ai_request = None
                if scene is not None:
                    current = self.session.scene_snapshot(current_only=True)
                    self._start_scene(scene if available or current is None else current, full=full)
                else:
                    self._set_ai_status("Waiting for visible objects in the recording.")
        if (self.ai_enabled.get() and isinstance(self.source, Path) and snapshot.state == "active"
                and self.ai_job is None and self.ai_request is None and not self.ai_speaking and snapshot.seconds >= 2):
            scene = self.session.scene_snapshot()
            if (scene is not None and scene.seconds >= 1.5 and scene.seconds - self.ai_seconds >= 7
                    and any(obj.depth_m is not None for obj in scene.objects)):
                self._start_scene(scene)

    def _close_inventory(self):
        if self.inventory_window is not None:
            self.inventory_window.destroy()
            self.inventory_window = None

    def _show_inventory(self, result, time):
        self._close_inventory()
        window = self.inventory_window = tk.Toplevel(self.root)
        window.transient(self.root)
        window.title("Full scene")
        window.geometry("625x340")
        window.protocol("WM_DELETE_WINDOW", self._close_inventory)
        window.bind("<Escape>", lambda _: self._close_inventory())
        panel = ttk.Frame(window, padding=14)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text=f"Scene at {time} · {len(result.plan['objects'])} detections").pack(anchor="w")
        ttk.Button(panel, text="Close", command=self._close_inventory).pack(side="bottom", anchor="e", pady=(10, 0))
        body = ttk.Frame(panel)
        body.pack(fill="both", expand=True, pady=(9, 0))
        text = tk.Text(body, wrap="word", background=PANEL, foreground=TEXT, font=("Segoe UI", 12), padx=8, pady=8)
        scrollbar = ttk.Scrollbar(body, command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        text.insert("1.0", result.text)
        text.configure(state="disabled")

    def save_scene(self):
        live_scene, result = self.live_scene, self.last_scene
        if not (live_scene or result):
            return
        target = filedialog.asksaveasfilename(parent=self.root, title="Save analyzed scene", defaultextension=".json",
                                              filetypes=(("Scene data", "*.json"),))
        if not target:
            return
        if live_scene:
            report = {"source": f"Camera {self.source}", "scene": live_scene,
                      "detector_weights": self.session.weights.name, "depth_model": self.session.depth_model.name}
            if self.session.prompt_embeddings is not None:
                report["prompt_profile"] = self.session.prompt_embeddings.name
        else:
            report = {"source": self.source.name, "scene": result.facts, "plan": result.plan,
                      "language_model": result.provider, "description": result.text,
                      "description_mode": "full" if result.full else "overview",
                      "detector_weights": self.session.weights.name,
                      "depth_model": self.session.depth_model.name if self.session.depth else None,
                      "normal_speed": self.session.realtime_review}
            if self.args.camera_calibration is not None:
                report["camera_intrinsics"] = asdict(self.args.camera_calibration)
        try:
            Path(target).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            self._set_ai_status(f"Could not save scene. {exc}")
        else:
            self._set_ai_status(f"Saved {Path(target).name}")

    def _describe_row(self, event):
        row = self.table.identify_row(event.y)
        if row:
            self.table.focus(row)
            self.table.selection_set(row)
            self.describe()

    def _announce(self, phrase):
        self.recent_speech.clear()
        self.observation.set(phrase)
        if self.enabled.get():
            self.speech.say(phrase)

    def describe(self):
        snapshot = self.session.snapshot() if self.session else STOPPED
        direction = self.session.direction if self.session else REFERENCE_LABELS[self.reference.get()]
        if (self.session and self.session.realtime_review and snapshot.state == "active"
                and monotonic() - snapshot.captured_at > STALE_AFTER):
            self._announce("Current analysis is delayed.")
            return
        if (self.session and self.session.depth_speech and snapshot.state in ("active", "ended")
                and snapshot.frame is not None and snapshot.objects):
            focused = self.table.focus()
            candidates = sorted(snapshot.objects, key=lambda obj: obj.depth_m is None)
            obj = next((item for item in candidates if str(item.track_id) == focused), candidates[0])
            self._announce(depth_review_phrase(obj, snapshot.frame.shape[1]))
        else:
            if self.session and self.session.live_narration:
                snapshot = replace(snapshot, objects=tuple(
                    obj for obj in snapshot.objects if obj.label not in SURFACE_REVIEW_LABELS))
            self._announce(scene_description(snapshot, direction))

    def _voice_label(self):
        self.voice_button.configure(text="Voice on" if self.enabled.get() else "Voice off")

    def toggle_speech(self):
        self.enabled.set(not self.enabled.get())
        self._voice_label()
        if not self.enabled.get():
            self.recent_speech.clear()
            self.speech.stop()

    def stop(self):
        if self.session:
            self.session.stop()
        self.recent_speech.clear()
        self.speech.stop()
        self._reset_ai()
        self.observation.set("Stopped.")

    def close(self):
        self.stop()
        self.root.destroy()

    def _refresh_controls(self):
        busy = bool(self.session and not self.session.finished)
        can_replay = isinstance(self.source, Path) and not busy
        controls = (busy, can_replay)
        if controls == self.controls_state:
            return
        self.controls_state = controls
        state = "disabled" if busy else "normal"
        for widget in (self.start_button, self.open_button, self.camera_entry,
                       self.play_mode, self.inspect_mode, self.depth_check, self.ai_check):
            widget.configure(state=state)
        if SAMPLE_VIDEO.is_file():
            self.sample_button.configure(state=state)
        self.replay_button.configure(state="normal" if can_replay else "disabled")
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.direction_box.configure(state="disabled" if busy else "readonly")
        if self.indoor_models_available:
            self.indoor_models_check.configure(state=state)

    def _draw(self, snapshot, playback=None):
        source = playback[1] if playback else snapshot.frame
        canvas_width = max(1, self.picture.winfo_width())
        canvas_height = max(1, self.picture.winfo_height())
        center = (canvas_width // 2, canvas_height // 2)
        if source is None:
            self.photo = None
            self.picture.itemconfigure(self.preview_image, image="")
            self.picture.coords(self.preview_label, *center)
            self.picture.itemconfigure(self.preview_label, state="normal")
        else:
            height, width = source.shape[:2]
            scale = min(canvas_width / width, canvas_height / height)
            frame = cv2.resize(source, (max(1, round(width * scale)), max(1, round(height * scale))),
                               interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
            # Analyzed boxes can only be drawn on their own frame.
            for item in () if playback else snapshot.objects:
                x1, y1, x2, y2 = (round(value * scale) for value in item.box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (191, 226, 102), 2)
                annotation = f"#{item.track_id} {item.label}"
                if item.depth_m is not None:
                    annotation += f"  ~{item.depth_m:.1f} m"
                (text_width, _), _ = cv2.getTextSize(annotation, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                left = max(0, min(x1, frame.shape[1] - text_width - 8))
                baseline = max(17, y1 - 3)
                cv2.rectangle(frame, (left, baseline - 17), (left + text_width + 8, baseline + 4), (30, 19, 11), -1)
                cv2.putText(frame, annotation, (left + 4, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (251, 245, 237), 1, cv2.LINE_AA)
            self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.picture.coords(self.preview_image, *center)
            self.picture.itemconfigure(self.preview_image, image=self.photo)
            self.picture.itemconfigure(self.preview_label, state="hidden")

    def _draw_table(self, snapshot):
        count = len(snapshot.objects)
        label = "No detections yet"
        if snapshot.frame is not None:
            label = f"{count} visible"
            if isinstance(self.source, Path) or (self.session and self.session.live_narration):
                label += f" at {format_time(snapshot.seconds)}"
        self.detections_label.set(label)
        visible = {str(item.track_id) for item in snapshot.objects}
        for old in self.table.get_children():
            if old not in visible:
                self.table.delete(old)
        for item in sorted(snapshot.objects, key=lambda obj: obj.track_id):
            distance = "—" if item.depth_m is None else f"~{item.depth_m:.1f} m"
            row = str(item.track_id)
            values = (f"#{item.track_id} {item.label.capitalize()}", item.image_region, distance)
            if self.table.exists(row):
                self.table.item(row, values=values)
            else:
                self.table.insert("", "end", iid=row, values=values)

    def _show_live_dashboard(self, enable):
        self.right_title.configure(text="Live measurements" if enable else "Detections")
        self.scene_button.configure(state="disabled" if enable else "normal")
        if enable:
            for widget in (self.right_count, self.table_help, self.full_scene_button, self.table_area):
                widget.pack_forget()
            self.live_dashboard.frame.pack(fill="both", expand=True)
        else:
            self.live_dashboard.frame.pack_forget()
            self.right_count.pack(anchor="w", pady=(1, 8))
            self.table_help.pack(side="bottom", anchor="w", pady=(8, 0))
            self.full_scene_button.pack(side="bottom", anchor="w", pady=(8, 0))
            self.table_area.pack(fill="both", expand=True)

    def _refresh_live_dashboard(self, snapshot):
        depth, error = self.session.live_depth()
        scene = (depth or snapshot) if snapshot.state == "active" and snapshot.frame is not None else None
        key = (snapshot.state, scene.sample if scene else None, depth is not None, error)
        if key == self.live_scene_key:
            return
        self.live_scene_key = key
        self.live_scene = build_live_scene(scene, self.args.camera_calibration, self.args.wearer_offset) if scene else None
        status = snapshot.detail
        if error:
            status = f"Depth model unavailable. {error}"
        elif scene is not None:
            time = f"{scene.seconds:.1f} s"
            if depth:
                source = self.live_scene["intrinsics_source"]
                lens = ("calibrated lens" if source == "camera_calibration"
                        else "assumed 60° camera field of view")
                if source == "resolution_mismatch_assumed_60_deg":
                    lens += " (calibration size differs)"
                status = f"{time}  ·  Estimated webcam geometry  ·  {lens}"
            else:
                status = f"{time}  ·  Image coordinates  ·  Waiting for usable depth"
        self.live_dashboard.update(self.live_scene, status)
        self.save_scene_button.configure(state="normal" if self.live_scene else "disabled")

    def _refresh(self):
        snapshot = self.session.snapshot() if self.session else STOPPED
        self._refresh_controls()
        if self.speech.error and self.audio_status.get() != self.speech.error:
            self.audio_status.set(self.speech.error)
            self.audio_error_label.grid(row=7, column=0, sticky="w")
        depth_preview = bool(self.session and self.session.depth_speech)
        realtime = bool(self.session and self.session.realtime_review)
        live_narration = bool(self.session and self.session.live_narration)
        live_geometry = bool(self.session and self.session.live_geometry)
        if live_geometry:
            self._refresh_live_dashboard(snapshot)
        self._refresh_scene(snapshot)
        scene_owns_voice = bool(isinstance(self.source, Path)
                                and (self.ai_enabled.get() or self.ai_job or self.ai_request or self.ai_speaking
                                     or monotonic() < self.ai_caption_until))
        continuous = realtime or live_narration
        playback = self.session.playback_frame() if continuous and snapshot.state not in ("error", "stopped") else None
        if snapshot.state != self.last_state:
            self.status.set(snapshot.detail)
            self.state_label.set({"active": "Playing" if realtime else "Active", "starting": "Loading",
                                  "limited": "Low visibility", "stale": "Delayed", "error": "Error",
                                  "ended": "Finished", "stopped": "Ready"}[snapshot.state])
            if snapshot.state in ("limited", "stale", "error") or (
                snapshot.state == "ended" and not (depth_preview or realtime)
            ):
                self._announce(snapshot.detail)
            elif snapshot.state == "active" and self.last_state in ("starting", "limited", "stale"):
                if not realtime or self.last_state != "starting":
                    self._announce("Observations available." if self.last_state == "starting" else "Observations resumed.")
            self.last_state = snapshot.state
        if continuous and snapshot.state in ("active", "ended"):
            narration = self.session.take_narration()
            if narration and not scene_owns_voice and monotonic() - narration.captured_at <= STALE_AFTER:
                self.observation.set(narration.message)
                if self.enabled.get():
                    self.recent_speech.offer(narration.message, narration.captured_at, narration.message_priority)
            if self.enabled.get():
                self.recent_speech.tick()
            if depth_preview or live_narration:
                ready = scene_owns_voice or not self.enabled.get() or (
                    self.recent_speech.pending is None and self.speech.is_idle())
                self.session.set_speech_ready(ready)
        elif snapshot.message and not scene_owns_voice and snapshot.sample != self.last_message:
            self.last_message = snapshot.sample
            self._announce(snapshot.message)
        table_state = (snapshot.sample, snapshot.state)
        if not live_geometry and table_state != self.last_table:
            self._draw_table(snapshot)
            focus = next((obj.label for obj in snapshot.objects if obj.track_id == snapshot.motion_focus), None)
            self.motion_label.set(describe_view_motion(snapshot.view_motion, focus))
            self.last_table = table_state
        current_frame = playback[0] if playback else snapshot.sample
        render = (current_frame, snapshot.state, self.picture.winfo_width(), self.picture.winfo_height())
        if render != self.last_render:
            self._draw(snapshot, playback)
            duration = self.session.video_duration if self.session else None
            seconds = playback[2] if playback else snapshot.seconds
            if duration and snapshot.state == "ended":
                seconds = duration
            time_label = f"{format_time(seconds)} / {format_time(duration)}" if duration else ""
            self.video_time.set(time_label)
            self.progress.set(min(seconds / duration, 1) if duration else 0)
            self.last_render = render
        if (depth_preview and not realtime and snapshot.state == "active" and snapshot.message
                and (scene_owns_voice or not self.enabled.get() or self.speech.is_idle())):
            self.session.finish_review_sample(snapshot.sample)
        self.root.after(33 if continuous else 70, self._refresh)


def format_time(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}:{seconds:02d}"


def configure_tk_libraries():
    if os.name != "nt":
        return
    libraries = Path(sys.base_prefix) / "tcl"
    for variable, name, version, script in (
        ("TCL_LIBRARY", "tcl", tk.TclVersion, "init.tcl"),
        ("TK_LIBRARY", "tk", tk.TkVersion, "tk.tcl"),
    ):
        directory = libraries / f"{name}{version}"
        if (directory / script).is_file():
            os.environ.setdefault(variable, str(directory))


def launch(source, args):
    configure_tk_libraries()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"Could not open the desktop window. Check this Python installation's Tcl/Tk files. {exc}") from exc
    DesktopWindow(root, source, args)
    root.mainloop()
