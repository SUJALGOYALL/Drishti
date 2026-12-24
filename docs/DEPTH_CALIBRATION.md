# Check whether a scale correction helps

The metric model overestimated depth in the first Kinect sample. A scale correction is one hypothesis. Measure it on one set of recordings and judge it on fresh recordings before using it.

1. With the same phone camera, mount and lens setting, record a centered object at measured positions around 1, 2 and 3 meters. Use the [depth measurement format](DESKTOP_DEPTH.md).
2. Record a second set with a different arrangement, background or target object. Keep the camera setup the same. Label the holdout distances using the tape measurements. Keep all frames from each source recording together.
3. Create a manifest alongside your measurement CSVs:

```json
{
  "fit": [{"run": "fit-replay", "measurements": "fit.csv"}],
  "holdout": [{"run": "holdout-replay", "measurements": "holdout.csv"}]
}
```

From the repository root, run:

```powershell
.\.venv\Scripts\python -m prototype.calibrate_depth ".\runs\depth-calibration.json"
```

The output compares raw and scaled holdout errors with missing estimates still counted in coverage. A smaller median error alone can hide a large individual error. Review the largest errors, the number of estimates within 20%, and each sample before using a correction. The current tool reports candidate scales. It leaves operational narration unchanged.
