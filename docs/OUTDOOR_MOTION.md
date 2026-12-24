# Outdoor traffic tracking

The [outdoor clip index](../clips/outdoor-forward/README.md) links the source clips, annotated videos and per-instance motion logs. Run analysis in recorded replay. The feature retains individual IDs, time, image direction, box evidence and a separate sequence of model depth samples for each ID.

## What the report supports

- The coordinates label left and right from the camera view. The estimated depth uses meters along the optical axis. It depends on a monocular RGB model trained on outdoor scenes. [Outdoor depth checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf)
- The motion report retains a rolling two-second history for each visible ID. The depth slope uses a median of pairwise slopes over at least four consecutive observations. Large mask depth spread, short histories, clipped boxes and camera sweeps can leave motion cues blank.
- A combined closing or receding candidate requires agreement between depth trend and apparent box scale. A side-pass shape candidate needs a stable image side and a grow-then-shrink pattern. These are hypotheses for playback review. Camera translation, rotation and occlusion can produce similar cues.
- World speed and a grounded stopped state require separating camera motion from object motion. A useful reference is a synchronized metric depth stream with calibrated camera poses, independent tracked vehicle positions or speed, and the same object visible across samples.

## Observed results

- In clip 03, car #3 stayed under one ID for 15 samples, spanning 0.0–3.5 seconds. Its box grew while the model's depth decreased. Clip 02 motorcycle #34 generated four combined closing cues over a nine-sample track. The nearby pedestrian in that clip remained under one ID for ten samples, with no combined closing cue.
- The broad detector mislabeled a van as a bus in clip 06. Bus labels alone therefore did not verify a passing or stopped bus in this batch.
- In the SANPO chest-camera replay, 30 stereo-paired frames yielded 43 usable object-depth comparisons. Median absolute optical depth error was **6.94 m** and the 90th percentile was **16.93 m**. Across 14 overlapping trajectory windows, median absolute optical-depth-rate error was **2.54 m/s**. These within-excerpt measurements compare visible regions selected by the same object mask against stereo depth. Audio uses ordinary object descriptions.

## Reproduce an outdoor replay

The mixed recognition profile and the outdoor metric-depth checkpoint are local. Use a fresh output file for the track report.

```powershell
.\.venv\Scripts\python -m prototype --video .\clips\outdoor-forward\03-anand-approaching-cars.mp4 --weights .\models\yoloe-26s-seg.pt --prompt-embeddings .\models\yoloe-26s-mixed.npz --image-size 480 --sample-period 0.25 --depth-model .\models\depth-anything-outdoor-small
.\.venv\Scripts\python -m prototype.track_motion --run .\runs\outdoor-forward\03-anand-approaching-cars\replay-mvhw5n3q --output .\runs\outdoor-motion-recheck.json
```

The stereo check uses the locally retained SANPO sample frames and depth maps.

## Export the complete replay data

Add `--scene-context` for per-sample object and pair records alongside the raw detection log. Add `--camera-calibration` with intrinsics for the exact replay size to compute camera XYZ and distances between the estimated object points. Image centers and pair offsets in pixels are available with or without intrinsics.

Camera XYZ is in meters from the lens with +X right, +Y down, and +Z forward along the optical axis. The signs of azimuth and elevation are positive right and up, respectively. Pair offsets use the second object minus the first in the same camera axes. The model estimates optical depth. Missing 3D values are `null`.

```powershell
.\.venv\Scripts\python -m prototype.compare_sanpo_depth --reference .\tmp\outdoor-sources\sanpo --run .\runs\outdoor-forward\06-chest-camera\replay-5y5cbtst --output .\runs\outdoor-stereo-recheck.json
```
