# Indoor spatial replay

Drishti turns a replay frame into an inspectable scene record. Each object can have an image mask, a position relative to the camera, and a position in the room. Objects also have pairwise distances when their visible surfaces have usable depth. The same scene record drives the plot and feeds the desktop narrator.

## Model choices

| Task | Tested in this replay | Candidate for comparison |
|---|---|---|
| Name and outline objects | YOLOE-26s-seg with the 40-prompt baseline and a 61-prompt indoor replay profile | SAM 3 for an offline pass over additional text prompts. Grounding DINO can propose open-vocabulary boxes for a separate mask model. Compare against human-labeled visible instances, including small, occluded and unfamiliar objects. [YOLOE](https://docs.ultralytics.com/models/yoloe/), [SAM 3](https://github.com/facebookresearch/sam3), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) |
| Estimate depth and dimensions | Registered iPad LiDAR for reference geometry. Depth Anything V2 Indoor Small and Base for RGB-only comparison | MoGe-2 produces a metric point map. DA3METRIC-LARGE predicts canonical depth with a documented focal-length conversion. Apple Depth Pro predicts depth and focal length. Compare each on the same masks and on separate clips captured with the intended mount. [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [MoGe-2](https://github.com/microsoft/MoGe), [DA3 Metric Large](https://huggingface.co/depth-anything/DA3METRIC-LARGE), [Depth Pro](https://github.com/apple/ml-depth-pro) |
| Track the camera and map the room | Synchronized ARKitScenes pose and intrinsics | Use a calibrated RGB-D or stereo camera for desktop trials. ORB-SLAM3 supports RGB-D, stereo and visual-inertial configurations. Evaluate trajectory and rotation against a marked course. [ARKitScenes data format](https://github.com/apple/ARKitScenes/blob/main/DATA.md), [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) |
| Narrate geometry | Qwen 2.5 0.5B selects recorded objects and a relationship by ID. Piper speaks a description generated from their fields | Compare listener comprehension, time to first useful detail and appropriate omissions before changing the model or adding more facts to the default readout. |

Use open-vocabulary detection to expand label coverage. A second pass with more prompts may recover missed visible items, and unclassified geometry can still appear in the point cloud. Complete object recall cannot be inferred from detection counts. The physical size of hidden sides, surfaces outside the view, and distances through depth gaps require additional observations or stay unknown.

## What each measurement means

- **2D evidence** uses image pixels from the local clip, with origin at the top left and Y increasing downward. The detector label, score, box and mask are logged together.
- **Optical depth** is the sensor depth along the optical axis in meters. The adapter keeps high-confidence registered LiDAR pixels from 0.15 to 8 m for 3D reconstruction. It projects each retained pixel `(u, v)` using `X = (u - cx) * Z / fx`, `Y = (v - cy) * Z / fy`, and the synchronized camera pose.
- **Camera-relative 3D position** is `[right, up, horizontal forward]` in meters from the lens with gravity up. Range is the straight-line distance to the median visible surface point in that coordinate frame. Azimuth is signed degrees from the camera's horizontal heading, positive to the right. Elevation is signed degrees above the horizontal. A wearer range requires a measured offset from the lens to the wearer reference point in the same axes. These handheld clips have no wearer calibration.
- **Room coordinates and camera motion** use the per-scan ARKitScenes metric world with positive Z up. Motion gives displacement in the starting camera's axes and heading change between sampled poses. World IDs are tentative associations of same-label, nearby visible centers. One world ID can match at most one detection per sample. An ID can split after occlusion or merge similar objects. Camera motion alone gives no body motion measurement for handheld footage.
- **Vertical measurements and dimensions** describe visible surface points. Extents are the 5th-to-95th percentile spans along the camera-relative axes. The detected floor gives a vertical height interval. The detected ceiling gives vertical clearance above the visible top. A floor or ceiling hypothesis must recur in three samples within 8 cm in the scan world, and can still be mislabeled. Camera-aligned extents can change with viewpoint and are not full object dimensions. Logging a whole-object length, breadth and height requires a separately validated multi-view object model or physical measurements.
- **Pairwise distances** include the offset vector from the first visible center to the second, the horizontal and straight-line center separations, and an approximate gap between sampled visible surfaces. A missing value is `null`. Pair distances give spatial relationships and do not certify a passage or route.

## Results from the new clips

Seven frames per clip at 2, 6, 10, 14, 18, 22 and 26 seconds. All 14 reference frame matches passed the RGB correlation gate, with observed correlations from 0.896 to 0.999. Counts refer to detections and pairs per sampled frame, so a physical object can appear repeatedly. The depth model comparison uses the baseline 40-prompt outputs.

| Clip | Detections with supported 3D | Object pairs with supported 3D | Candidate floor / ceiling frames | V2 Small / Base median absolute error |
|---|---:|---:|---:|---:|
| 01 Kitchen to hall | 20 / 33 | 52 / 89 | 3 / 0 | 0.37 m / 0.30 m |
| 03 Living room to doorway | 16 / 23 | 27 / 54 | 3 / 3 | 0.93 m / 0.85 m |

Each depth comparison compares the monocular prediction and LiDAR medians over the same valid mask pixels on one object. It compares optical-axis depth, distinct from the reported straight-line range. Base's largest absolute errors on the two clips were 0.95 m and 1.52 m. These comparisons cover confident LiDAR pixels in 36 detected regions and give no physical accuracy bound on range, wearer pose, pair separation or visible dimensions. Neither RGB-only model was selected to drive this narration.

The [expanded vocabulary](../models/spatial-extra-prompts.txt) produced 42 and 37 detections respectively, with 27 in each clip receiving 3D coordinates. It produced 103 and 66 pairs with supported 3D. Visual inspection at 10 seconds in the living room confirmed that the baseline missed the bongo drums and labeled a storage chest as a coffee table. The expanded profile found the drums ahead at about 2.4 m and correctly labeled the chest at about 2.6 m. The chair measured 1.92 m at 28.93° right. The chair and chest were about 1.1 m apart between visible centers. Overlapping drum detections still occur. These counts measure output coverage, while a full recall score requires exhaustive frame labels.

## Reproduce on the laptop

The installed weights and references are already local. The default sample times are supported by the RGB subsets in `tmp/spatial-reference`. For new sample times use the full reference RGB archive. To re-create the reference folder from the official [ARKitScenes raw dataset](https://github.com/apple/ARKitScenes/blob/main/DATA.md), place `lowres_wide.zip`, `lowres_depth.zip`, `confidence.zip`, `lowres_wide_intrinsics.zip` and `lowres_wide.traj` under `tmp/spatial-reference/<scan ID>`. Refer to the release license in [the clip directory](../clips/indoor-forward/ARKITSCENES-LICENSE.txt).

```powershell
.\.venv\Scripts\python -m prototype.spatial_replay --clip .\clips\indoor-forward\03-living-room-to-doorway.mp4 --reference .\tmp\spatial-reference --compare-depth small --compare-depth base --output .\runs\spatial-living-room-retest
.\.venv\Scripts\python -m desktop.spatial_review --run .\runs\spatial-living-room-retest --at 10 --wav .\runs\spatial-living-room-retest\narration.wav
.\.venv\Scripts\python -m prototype.spatial_preview --run .\runs\spatial-living-room-retest --at 10 --output .\runs\spatial-living-room-retest\preview.png
```

To use the expanded profile, add `--prompt-embeddings .\tmp\spatial-reference\indoor-expanded.npz` to the replay command. To regenerate that file, follow the [YOLOE setup](VISION_MODELS.md#install-the-optional-model-files), combine the lines in `models/indoor-vision-prompts.txt` and `models/spatial-extra-prompts.txt` in that order, then call `set_classes` and `save_prompt_embeddings` using the combined prompts.

The replay requires a new output directory. The preview uses Matplotlib. The audio command uses the local Ollama model and installed Piper voice. If Ollama is unavailable, the command reports that and reads observations in distance order.

### Watch the video with narration

The replay and speech commands create files. Use the export command to make a standard MP4 that opens in a media player. It starts the clip at the selected sample and plays the matching narration immediately. The map and object distances describe that sample while the recorded video plays at its original speed.

```powershell
.\.venv\Scripts\python -m pip install imageio-ffmpeg==0.6.0
.\.venv\Scripts\python -m desktop.spatial_export --run .\runs\spatial-living-room-retest --clip .\clips\indoor-forward\03-living-room-to-doorway.mp4 --at 10 --wav .\runs\spatial-living-room-retest\narration.wav --output .\runs\spatial-living-room-retest\spatial-review.mp4
Invoke-Item .\runs\spatial-living-room-retest\spatial-review.mp4
```

| Output | Contents |
|---|---|
| `spatial-events.jsonl` | One row per requested clip time, including match status, source clocks, camera pose and calibration, support checks, detection masks, coordinates, relationships and depth comparisons |
| `narration-facts.jsonl` | Compact scene records with the same IDs, angles, coordinates and part-to-part distances. The narrator picks a short overview from these records. |
| `world-landmarks.json` | Tentative cross-frame objects and number of reobservations |
| `visible-world.ply` | RGB point cloud in room coordinates. Each occupied 3 cm cell contributes a sampled point. |
| `summary.json` | Detector, source, reference coverage and model comparison statistics |

The next desktop trial should record a chest-mounted RGB-D camera with a measured mount offset and a marked route. Score per-instance detection recall, distance and angle errors, object-to-object and vertical measurement errors, tracking stability, and latency on held-out recordings before using the geometry in continuous spoken guidance. The current replay describes sampled observations.
