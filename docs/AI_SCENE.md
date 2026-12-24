# AI scene narration

Open [Start Drishti.cmd](../Start%20Drishti.cmd), choose **Open video** or **Try sample**, and turn on **Voice**. Press **F3** for an overview of up to four object types, grouped by left, center and right. Press **F4** for every detection in the analyzed view. The full description groups repeated items, gives the range of known depths and calls out missing estimates. **AI scene summaries** requests periodic overviews. **Save scene** records the timestamp, objects, measurements, motion evidence and spoken text.

Launch the sample with automatic summaries from PowerShell in the project folder:

```powershell
.\.venv\Scripts\python.exe -m desktop --video .\clips\indoor-living-room.mp4 --weights .\models\yoloe-26s-seg.pt --real-time --ai-scene
```

YOLOE identifies visible objects and provides instance masks. Depth Anything supplies per-object estimates from the same frame. Drishti passes a small set of objects and relationships to Qwen 2.5 in the local Ollama service for the overview. Piper Lessac reads the description. The full description works directly from the detector output. The timestamp identifies the analyzed frame when the video has moved on.

The recording, image frames and audio stay on the computer. The vision system can miss objects and recognizes only what was visible to the camera. These descriptions support recorded review. Direction choices, safe passage, step counts and drop-off alerts require separately validated ground geometry and an aligned camera. Treat all reported distances as estimates.

To export spatial facts at every analyzed sample of a recording, run the replay exporter. The run folder contains `scene-context.jsonl` alongside the annotated video and detection log. The exporter computes the geometry without requesting a language summary at every sample.

```powershell
.\.venv\Scripts\python.exe -m prototype --video .\clips\indoor-living-room.mp4 --weights .\models\yoloe-26s-seg.pt --scene-context --output .\runs\indoor-scene-review
```

## Read the measurements

- `depth_m` is the estimated depth along the camera’s optical axis. `depth_spread_m` describes variation in the depth pixels used by the estimator.
- `depth_difference_m` is the difference of those axial estimates for two objects. `nearer` is reported only when the difference clears a conservative spread check. `horizontal` is the apparent left/right order in the image.
- `camera_distance_m` estimates straight-line distance from the camera to a point on the object. `point_separation_m` estimates straight-line separation between two representative points. Both fields require camera intrinsics for the actual recording. The points use the bounding-box center ray and the estimated depth from the object’s visible surface. Estimates are sensitive to occlusion, lens distortion, camera calibration and depth error.
- `view_motion` reports supported expansion, contraction or sideways sweep in the image. Its time interval is in clip seconds, scale change is fractional, and horizontal shift is a fraction of the image width. The estimator waits for consistent optical flow from several parts of the frame. A centered track can be named when its box size changes consistently with the view. Drishti phrases these cues as changes in the camera view. Estimating the wearer’s physical movement or someone’s facing direction requires additional evidence. Handheld turns, zoom and foreground motion can affect the image.

The sample living-room footage has no matching intrinsics. Its export leaves the straight-line fields empty. For a recording with measured intrinsics, pass `--camera-calibration .\path\camera.json`. The file holds `width`, `height`, `fx`, `fy`, `cx` and `cy`, with focal lengths and principal point in pixels. Measure them for the lens, crop and resolution used by the recording and correct lens distortion before using this pinhole model. Drishti only applies intrinsics that match the video frame dimensions. [OpenCV camera model and calibration](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)

## Set up on another Windows computer

1. Install the desktop and vision checkpoints from [enhanced indoor vision](VISION_MODELS.md).
2. Install [Ollama for Windows](https://ollama.com/download/windows), then run `ollama pull qwen2.5:0.5b`. Drishti connects on loopback and can start the installed service when an AI scene is first requested. [Ollama structured output API](https://docs.ollama.com/capabilities/structured-outputs)
3. Run `.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt`. Save `en_US-lessac-medium.onnx` and `en_US-lessac-medium.onnx.json` under `models/voices/`. [Piper Python API](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/API_PYTHON.md) · [Lessac voice model files](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/medium)

If the local language service is unavailable, the UI reports the fallback and describes the detected objects using the same rules. If neural synthesis is unavailable, it uses the installed Windows speech voice.
