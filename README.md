# Drishti

Drishti is a Windows-first computer vision prototype for describing a camera view to people who are blind or have low vision. It runs on a laptop, takes a live camera feed or a recorded clip, and speaks short observations about objects, directions, and estimated distances.

The browser dashboard lets you record and replay clips, inspect the exact frame behind a depth estimate, and export the structured scene data used for narration. Drishti is intended for supervised evaluation. Distance estimates, obstacle coverage, and response times still need validation on the intended camera and route before they can support walking directions.

## Try it on Windows

Install Python 3.13. From the repository root, set up the environment and download the baseline detector:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-depth.txt
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o models/yolo11n.pt
.\.venv\Scripts\python.exe -m prototype --demo
```

The demo writes an annotated replay, captions, and a detection log to `runs/`. To use the dashboard with estimated distances, install the **Depth Anything V2 Metric Indoor Small** files under `models/depth-anything-indoor-small/`. Follow the [depth model setup](docs/DESKTOP_DEPTH.md#set-up-the-optional-model-on-another-computer) and, for more indoor object categories, the [optional YOLOE setup](docs/VISION_MODELS.md#install-the-optional-model-files).

### Capture dashboard

```powershell
.\.venv\Scripts\python.exe -m desktop.dashboard --open
```

You can also double-click [Open Drishti Dashboard.cmd](Open%20Drishti%20Dashboard.cmd) and return to [the local dashboard](http://127.0.0.1:8765/) while the service is running.

- **Live camera** opens the laptop camera. Enable **Save recording**, then select **Stop** to finalize the MP4.
- **Video replay** opens a local video at its recorded pace. Use **Add video** to import a clip or select a saved camera recording.
- **Depth frame** shows the image behind the selected depth record. **Objects**, **Relations**, and **Scene JSON** expose track IDs, camera-relative XYZ, ranges, confidence, and pairwise offsets.
- **Spoken descriptions** uses a local browser voice. **Local AI summaries** optionally uses the installed Ollama `qwen2.5:0.5b` model to select observations for a summary.
- **Log check** compares an estimated range with a tape measurement you enter. Download scene logs and timing summaries after the run.

For the original Windows desktop window, run `python -m desktop` from the same virtual environment. For a command-line export of your own clip, run `python -m prototype --video path/to/clip.mp4`. [Dashboard controls and output formats](docs/CAPTURE_DASHBOARD.md) · [Desktop controls](docs/DESKTOP_APP.md)

## How it works

Camera capture keeps the newest available frame moving through the pipeline. The detector and tracker assign object IDs, while an asynchronous depth worker estimates distances on selected frames. The dashboard, log, and narration share the timestamped scene record. Camera-relative XYZ is measured in meters from the lens, with +X right, +Y up, and +Z forward.

An offline reconstruction pipeline fuses recorded LiDAR depth and camera poses into a triangle mesh. That mesh serves as a comparison for the live camera estimates. The browser dashboard currently provides camera-relative geometry and image-motion evidence. Its world-pose field is reserved for a future live pose estimator. [Architecture](docs/ARCHITECTURE.md) · [Indoor reconstruction method](docs/INDOOR_RECONSTRUCTION.md)

## Test and evaluate

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m desktop.dashboard_test --video path/relative/to/clips.mp4
```

The dashboard test uses a downloaded or locally provided clip under `clips/`. With the locally prepared forward-facing dataset, double-click [Test Drishti Dashboard.cmd](Test%20Drishti%20Dashboard.cmd) to run the living-room replay. Add `--ai` to test the local language model. Source and license information is available in the [clip catalog](clips/SOURCES.md).

| Recorded check | Result |
| --- | --- |
| Living-room browser replay | About 0.47 s P95 from capture to scene data in the AI-enabled test, and about 2.4 s P95 to the browser speech-start report in a separate replay. |
| Estimated camera range | About 0.87 m median absolute error across 10 object matches to the living-room LiDAR reference. |
| Offline LiDAR reconstruction | 93.5% of held-out depth rays were within 10 cm of the mesh on the selected 5–30 s portion of the same living-room clip. |

These measurements are specific to their recorded runs. The next milestone is a measured route with a physical camera to check tracking, range error, and missed obstacles. Android is a later stage. [Roadmap](docs/ROADMAP.md) · [Safety requirements](docs/SAFETY_REQUIREMENTS.md)

## Repository layout

| Directory | Contents |
| --- | --- |
| `desktop/` | Windows desktop app, local browser dashboard, recording, narration, and testing tools |
| `prototype/` | Replay inference, tracking, depth calibration, evaluation, and 3D reconstruction |
| `models/` and `clips/` | Model setup notes, prompt lists, clip sources, and dataset licenses |
| `tests/` and `training/` | Regression tests and experimental training tools |
| `docs/` | Design, validation, setup, and roadmap |

Recordings, model binaries, generated runs, and private configuration stay in your local workspace. Third-party models and datasets have their own terms, linked in their setup guides.
