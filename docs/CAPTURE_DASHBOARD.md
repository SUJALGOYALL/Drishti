# Capture dashboard

On Windows, double-click **Open Drishti Dashboard.cmd** in the repository or run the command below. Bookmark [the local dashboard](http://127.0.0.1:8765/) while the launcher is running. A second launcher invocation opens the same service.

```powershell
.\.venv\Scripts\python.exe -m desktop.dashboard --open
```

- **Video replay** opens a local clip in real time. The default is the forward-facing living-room walkthrough. **Add video** copies a chosen file into the local clips library.
- **Live camera** opens the selected Windows camera by index. With **Save recording** checked, **Stop** finalizes a silent MP4. The recording appears under **Video replay**. The timestamp log relates each encoded frame to its original capture time.
- **Depth frame** shows the image, object IDs and ranges from the exact frame used by the depth record. **Scene JSON** exposes the same record that supplies narration. Use **Relations** for object-pair offsets and separations.
- **Spoken descriptions** uses a local browser voice where available. **Test voice** checks the local voice. **Local AI summaries** optionally starts or connects to local Ollama and uses the installed `qwen2.5:0.5b` model to select object IDs. The app assembles the phrasing from those observations. Delayed AI results are skipped while the regular descriptions continue.
- For a controlled tape check, hold the camera still, select an object with depth, and enter a measured distance from the lens to the same visible part of the object. The app logs the estimated range, manual reference and absolute error.

Use `--camera-calibration path/to/intrinsics.json` for lens calibration matching the actual capture resolution. Replay uses the assumed lens model. Scene XYZ and pair offsets are in meters, with +X right, +Y up and +Z forward relative to the camera lens. The scene record includes image-space motion evidence. A persistent world pose is still unavailable for these laptop camera sessions. Object IDs are local to one run.

## Repeatable test

Double-click **Test Drishti Dashboard.cmd** or from PowerShell run:

```powershell
.\.venv\Scripts\python.exe -m desktop.dashboard_test
```

Add `--ai` to include the installed local Ollama model in the smoke test. The script starts an isolated local service, plays the living-room clip for 30 seconds after startup, and verifies the preview, exact-frame depth evidence, scene journal and narration offers. When the matching LiDAR replay exists locally, the script compares box-matched objects whose timestamps are within 0.30 seconds and saves `lidar-comparison.json`. The comparison measures range agreement on matching detections in this recording. Use the camera and a measured route for live validation.

## Files and timing

After a run stops, download the scene log, run summary and optional recording from the dashboard. The files are saved under `runs/dashboard/<run-id>/`.

| File | Contents |
| --- | --- |
| `events.jsonl` | Session configuration, scene revisions, narration references, range checks and speech start reports. A depth revision carries the same sample and frame IDs as its detection revision. |
| `summary.json` | Timing percentiles, sample counts, run status and any manual range checks. |
| `recording.mp4` and `recording-frames.jsonl` | Optional no-audio 15 fps recording and per-frame mapping to the source capture clock. |

Capture-to-scene latency starts when OpenCV delivers a frame and ends when the detection record is ready. The speech metric extends to receipt of the browser's speech-start event and includes local reporting delay. Both are workstation measurements. Measure camera exposure-to-audible speech and hazard recall on the intended device and route before using these observations for walking directions. [Browser speech start event](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisUtterance/start_event)
