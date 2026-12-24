# Drishti Desktop

Open [Start Drishti.cmd](../Start%20Drishti.cmd) on this Windows laptop, or run this from the project folder:

```powershell
.\.venv\Scripts\python -m desktop --speak
```

Choose **Try sample** to open the included indoor clip or **Open video** to choose a recording from your computer. **Replay** starts the last video again with the selected options. The preview has a playback clock and the detection list shows the time of the analyzed frame. **Voice on/off** controls automatic speech, and **Describe** reads the selected detection when available. Double-click a detection to describe it directly.

Use **Start camera** for the default webcam. Open **Camera settings** to change the camera number or direction reference. Try camera 0 first or 1 if you have a second webcam. If the camera is unavailable, check Windows camera privacy settings and close other programs using it.

## Live narration

Open [Start Live Drishti.cmd](../Start%20Live%20Drishti.cmd), or run this from the project folder:

```powershell
.\.venv\Scripts\python -m desktop --live-geometry --camera 0
```

The selected webcam and voice start automatically. The preview keeps moving while the detector analyzes the latest frames. Drishti speaks short groups of visible objects and their camera-relative positions. Press **F2** to hear the current scene on demand and **Esc** to stop. Camera 0 is usually the built-in webcam. Use **Camera settings** or change `--camera` to select a connected camera. Replace `--live-geometry` with `--live-narration` to run the lighter voice and camera preview.

Start with the laptop stationary and pan slowly across a chair or table during the first test. Left and right are from the camera's view. Live narration is intended for scene description during supervised testing.

## Live measurements

- **Object coordinates** lists detector IDs, image-center pixels, image regions, estimated XYZ, lens range, and wearer range when configured. Select a row for bearing and elevation. The lens is the origin. In meters, +X points right, +Y up in the image, and +Z forward along the lens axis. These axes move with the camera. Image pixel coordinates start at the top left, with pixel Y increasing downward.
- **Between objects** lists every same-frame pair. B − A gives signed offsets from object A to object B. A negative ΔZ places B nearer to the lens than A. The direction text reports near or far when the observed difference passes the depth comparison's conservative threshold. Gap is the estimated 3D distance between the representative visible points.
- **3D view** plots object positions and a sparse point cloud sampled from the estimated depth image. **Top-down** shows X and Z and omits Y. **Save scene** exports the current sample with the signed coordinates, sampled scene points, model and calibration details, and pairing IDs. The headless log records one `live_geometry` row per accepted depth sample.

With the mixed prompt profile installed, live geometry uses 490 prompts, including [India-specific examples](../models/india-environment-prompts.txt) for homes, roads, farms, hospitals, hotels, and hostels. Each detected instance has its own track number, even when other instances share its label. Blue points in **3D view** fall outside all detection masks. The cloud still updates for frames with no named detections, and the JSON includes the blue points' indices in `unclassified_scene_point_indices`. These are depth surface samples. A question mark in the detections table marks a tentative surface label such as a pothole or open drain. Those labels are available for visual evaluation.

Regenerate the mixed profile from its source lists with:

```powershell
.\.venv\Scripts\python -m prototype.build_vision_profile
```

For a broader cataloging pass on local recordings, use the existing `--weights .\models\yoloe-26s-seg-pf.pt` option with the replay CLI. That checkpoint supplies its own vocabulary. In a smoke check on one street photo and three bedroom frames, the mixed profile added a bus, stop sign, nightstand and ceiling light to the detections. The prompt-free model proposed additional labels, including some clear mismatches. Measuring coverage requires independent per-instance labels. [YOLOE prompting modes](https://docs.ultralytics.com/models/yoloe/#choosing-a-prompting-mode)

The dashboard uses the installed Depth Anything V2 Indoor Small checkpoint. The heading shows when the frame was analyzed. The live feed and spoken object updates run separately from depth. Unsupported or expired estimates are blank. On the two paired indoor clips, this checkpoint had median absolute optical-depth errors of about 0.37 m and 0.93 m. See [the LiDAR comparison](SPATIAL_REPLAY.md#results-from-the-new-clips).

Without intrinsics, the preview assumes a 60° horizontal field of view. Set `--camera-calibration path.json` with the existing `width`, `height`, `fx`, `fy`, `cx`, `cy` format for matching capture dimensions. With matching calibration, add `--wearer-offset RIGHT UP FORWARD` in meters for a measured lens-to-wearer reference point on a rigid mount. The default `Lens` distance is camera range. The map is a camera-relative plot of visible points from one frame. The project uses [registered LiDAR and poses in the recorded replay](SPATIAL_REPLAY.md) for the calibrated room point cloud, floor and ceiling measurements.

For a fresh copy on another Windows machine, install Python 3.13 with Tcl/Tk, then run `py -3.13 -m venv .venv` and `.\.venv\Scripts\python -m pip install -r requirements-depth.txt`. The bundled desktop ZIP includes the local model files. Use the [model setup instructions](DESKTOP_DEPTH.md) for a source checkout without weights.

## Controls

| Action | Shortcut |
|---|---|
| Start the selected camera | Ctrl+Enter |
| Open a local video | Ctrl+O |
| Read the latest available scene summary | F2 |
| Request an AI description of the recorded scene | F3 |
| Describe all detections in the recorded scene | F4 |
| Stop capture or replay | Esc |

**Names only** is the default. **Relative to camera** uses the image as its reference. Select **Forward torso mount** only for an aligned fixed mount. Camera preview and detection rows include image regions such as upper left. These are regions of the visible frame. Camera observations cover the frame seen by the lens.

Enable **Estimate distance** before opening an indoor clip to show estimated depth in meters. With the voice on, Drishti reads selected objects and their estimated depths. Use the [depth measurement guide](DESKTOP_DEPTH.md) and [calibration check](DEPTH_CALIBRATION.md) to assess its accuracy. Windows speech uses the installed local voice.

The desktop launcher starts with **Normal speed**, and selects **Estimate distance** and **Indoor model** when the corresponding local files are installed. **Indoor model** switches to the indoor object detector. **Detailed review** estimates distance on every analyzed sample and uses the larger depth checkpoint when **Indoor model** is selected. [Model setup and comparison](VISION_MODELS.md)

To launch the indoor sample with normal-speed playback, distance and voice from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m desktop --video .\clips\indoor-living-room.mp4 --weights .\models\yoloe-26s-seg.pt --speak-estimated-depth --real-time
```

The video preview follows the recorded frame rate in **Normal speed** mode. The detector uses a smaller image and can skip samples on a busy CPU. When the voice is ready, Drishti groups up to three different detected object types in an update and computes their depths from the same frame. If an update arrives late, it expires. Detections in the side panel belong to the displayed analysis time. **Detailed review** draws boxes on the analyzed frame and can pause for speech.

Spoken positions use the camera image. High and low refer to image position. The depth is rounded to the nearest half meter along the camera's forward axis and announced as an estimate. A missing estimate is spoken as “depth unknown.”

Use **AI scene** for a short description of a recorded frame or select **AI scene summaries** for periodic descriptions. **Full scene** describes all detections for that view. Motion cues appear below the preview when the recorded view shows enough consistent change. **Save scene** exports the observations and motion evidence. [AI narration, voice and calibration](AI_SCENE.md)

## Validate a desktop setup

Use a controlled setting and a sighted reviewer. Start with the camera stationary, then move the camera while the reviewer watches the app. Check the following:

1. The preview matches the intended camera and the app says when observation is available. Place two objects of the same type in frame and review their separate track IDs.
2. Cover the lens and check that the app reports reduced visibility and omits detections. Uncover it and check recovery. Disconnect a removable camera during a session and check that the app reports unavailable or delayed analysis.
3. Play indoor clips with independent tape measurements and compare raw and calibrated depth on separate recordings. Include thin objects and positions off center.
4. Check the keyboard controls and status feedback with the user's screen reader and audio setup.

The desktop build is for supervised evaluation alongside established mobility aids. The model can miss objects and misidentify them, and an empty image or an empty detection list does not establish a clear path. The app does not give walking or road-crossing instructions.

## Capture performance evidence

```powershell
.\.venv\Scripts\python -m desktop --headless --video ".\clips\walk.mp4" --log ".\runs\desktop-check.jsonl"
.\.venv\Scripts\python -m desktop --headless --camera 0 --duration 35 --log ".\runs\camera-check.jsonl"
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The JSONL report records state transitions, observed processing time, frame age, selected announcements and the track IDs included in each message. These numbers end before the listener hears speech. Measure audible timing on the actual setup if you need end-to-end latency. The app processes frames locally. Live mode keeps the latest capture when processing falls behind. Detailed review processes each scheduled sample and can run slower than the clip. Headless logging is opt-in and contains metadata tracked by the application.
