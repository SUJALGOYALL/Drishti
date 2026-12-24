# Test depth on the desktop

Run an indoor clip with the metric depth model enabled:

```powershell
.\.venv\Scripts\python -m prototype --video ".\clips\walk.mp4" --depth --direction-reference none
```

The terminal and review video show approximate depth for each detected object. The event log stores a value in meters, the interquartile spread of its depth pixels, and a status. The model predicts a depth map from each detection frame. Drishti takes the median from the interior of the instance mask when available, or from the middle half of the detection box on each axis. It leaves the estimate blank if the region has too few valid samples, appears to mix surfaces at different depths, or is near a model limit. The spread is a check for mixed surfaces, not a confidence interval. [Enhanced indoor vision](VISION_MODELS.md)

Depth means distance along the camera's forward axis. It approximates camera-to-object distance for targets near the middle of the frame. Objects farther to the side need camera calibration to convert depth to straight-line distance. The model may measure the background if a box is loose or an object is thin. Its estimate also inherits wrong object labels from YOLO. Review the overlay and event log before using measured results to design spoken distance phrases.

## Compare with a tape measure

1. Fix the camera on a desk or mount. Put a recognizable object such as a chair in the center of the frame. Measure from the phone lens to the front face of the object at approximately 1, 2, and 3 meters.
2. Take a short steady clip at each position, or make a single clip with a pause at each distance. Use one sampled frame per position for a simple initial check. Note the frame number and track ID from `events.jsonl` and verify visually that the ID identifies the target.
3. Create a CSV with columns `frame,track_id,measured_m`. Keep the measured values independent of the model output. Run:

```powershell
.\.venv\Scripts\python -m prototype.evaluate_depth ".\runs\desktop-depth\replay-EXAMPLE" ".\runs\depth-measurements.csv"
```

The report gives the number of reference samples, how many received estimates, median absolute error, and signed error per sample. Keep missing estimates in the comparison. Repeat on a different wall or background and with a different object before drawing conclusions about accuracy.

## Check against paired RGB and reference depth

Download the [Open3D Redwood sample](https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip) and extract it to `tmp/rgbd/redwood`:

```powershell
.\.venv\Scripts\python -m prototype.evaluate_rgbd ".\tmp\rgbd\redwood" --output ".\runs\redwood-depth-benchmark.json"
```

The benchmark compares the model and the reference over the same inner region of each YOLO box. It excludes zeros in the reference and reports boxes without usable depth separately. The Redwood sample contains five correlated views of a rendered living room and stores depth in millimeters. [Redwood dataset origin](https://redwood-data.org/indoor/dataset.html) · [Open3D depth format](https://www.open3d.org/docs/latest/tutorial/geometry/rgbd_image.html#redwood-dataset)

For a real sensor check, use the [TUM Kinect sample distributed by Open3D](https://github.com/isl-org/open3d_downloads/releases/download/20220201-data/SampleTUMRGBDImage.zip). Place `TUM_color.png` in `tmp/rgbd/tum/color` as `00000.png` and `TUM_depth.png` in `tmp/rgbd/tum/depth` under the same name. Use `--units-per-meter 5000` and a different report filename. The source provides registered color and optical-axis depth. The comparison measures depth error in detected boxes without checking whether YOLO named each object correctly. [TUM file format and calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)

### First Small checkpoint benchmark results

The TUM image had nine detections and five boxes with usable reference measurements. All five model estimates were high. The median absolute error was 0.61 m and the largest was 0.75 m. None of the five was within 20% of the reference. The Redwood run produced two detections. Both box centers contained mixed reference depths, leaving no usable box comparisons. The measured phone and laptop replay remains the next independent check. Use that check and fresh holdout clips to evaluate any calibration change before adding meters to narration.

## Set up the optional model on another computer

```powershell
.\.venv\Scripts\python -m pip install -r requirements-depth.txt
$destination = "models\depth-anything-indoor-small"
New-Item -ItemType Directory -Force -Path $destination | Out-Null
foreach ($name in "config.json", "preprocessor_config.json", "model.safetensors") {
    curl.exe -fL "https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/resolve/8078d68/$name" -o "$destination\$name"
    if ($LASTEXITCODE -ne 0) { throw "Could not download $name" }
}
```

The depth checkpoint is about 99 MB and runs locally after setup. [Official indoor model card](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf)
