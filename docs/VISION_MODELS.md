# Enhanced indoor vision

Open [Start Drishti.cmd](../Start%20Drishti.cmd) and choose **Try sample**. **Indoor model** loads YOLOE-26s with [40 indoor object labels](../models/indoor-vision-prompts.txt), including towels, hanging clothes, and doormats. **Estimate distance** adds Depth Anything V2 Metric Indoor Small in **Normal speed** mode and Base in **Detailed review**. With **Voice on**, select a detection and press **F2** to hear that entry. Use **Detailed review** to inspect object positions and depths at every scheduled sample.

The same profile can be run by specifying the checkpoints directly.

```powershell
.\.venv\Scripts\python.exe -m desktop --video .\clips\indoor-living-room.mp4 --weights .\models\yoloe-26s-seg.pt --depth-model .\models\depth-anything-indoor-base --speak-estimated-depth
```

Replace `desktop` with `prototype`, remove `--speak-estimated-depth`, and add `--output .\runs\indoor-vision-review` to export the annotated video and its event log. The replay includes each detection’s label, score, mask polygon, track ID, camera-relative sector and depth estimate or status. When the detector supplies a mask, Drishti samples its interior to reduce background contamination. Depth is measured along the camera’s forward axis in meters. See [desktop depth](DESKTOP_DEPTH.md) for the coordinate frame and tape-measure experiment.

## Initial comparisons

- **Recorded living room.** The indoor profile produced a coffee-table detection on 53 of 57 sampled frames. It correctly labeled the fireplace in 10 samples and still confused it with a television in 11. The baseline yielded no coffee-table label and repeatedly labeled the fireplace a television. These counts describe this clip and include repeated views of the same objects. The clip has no measured distance references. [Clip source](../clips/SOURCES.md)
- **Paired RGB and depth.** On five identical boxes in one TUM Kinect image, median absolute error was 0.61 m for Small and 0.21 m for Base. The largest errors were 0.75 m and 0.32 m respectively. The reported comparison held the detector and sampling boxes fixed, so it measures the change in depth checkpoint. [TUM depth format](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)
- **Playback.** **Normal speed** keeps the indoor detector, runs it at a smaller input size, and uses the Small depth checkpoint. It combines up to three object types in each narration update. In one timed replay of the 11.4-second sample, the preview reached the last frame in approximately 12 seconds, the analysis processed 48 of 57 scheduled samples, and Windows speech synthesis produced three updates covering seven distinct object types. The larger depth checkpoint took roughly 1.4–1.7 seconds on samples that needed depth in the initial desktop playback check, so those phrases expired. Use **Detailed review** with the larger checkpoint when validating detections and distances.

Object detections and camera-axis depth describe visible objects. Assessing walkable space, drop-offs, head clearance, and steps requires separately checked geometry and measurements. An unrecognized region is unknown.

## Install the optional model files

1. Install `requirements-depth.txt`. The validated Ultralytics version is `8.4.250`. Earlier versions in this workspace produced incorrect results with the newer YOLOE checkpoint. The normal-speed mode uses the desktop app's [Small depth checkpoint](DESKTOP_DEPTH.md#set-up-the-optional-model-on-another-computer).
2. Save the [YOLOE-26s segmentation checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-26s-seg.pt) and [MobileCLIP2 text encoder](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts) in `models/`.
3. Download `config.json`, `preprocessor_config.json` and `model.safetensors` into `models/depth-anything-indoor-base/`. The Base weights use a noncommercial license. [Base model files](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf/tree/main) · [Depth Anything V2 license](https://github.com/DepthAnything/Depth-Anything-V2#license)
4. Generate the indoor label embeddings from the project root. This is a setup step. Once created, the `yoloe-26s-seg.npz` sidecar is loaded alongside the checkpoint during inference. [YOLOE prompt configuration](https://docs.ultralytics.com/models/yoloe/)

```powershell
.\.venv\Scripts\python.exe -m pip install "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
@'
import os
from pathlib import Path

models = Path("models").resolve()
os.chdir(models)
from ultralytics import YOLOE

model = YOLOE("yoloe-26s-seg.pt", task="segment")
model.set_classes(Path("indoor-vision-prompts.txt").read_text().splitlines())
model.save_prompt_embeddings("yoloe-26s-seg.npz")
'@ | .\.venv\Scripts\python.exe -
```
