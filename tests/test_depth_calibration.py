import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from prototype.calibrate_depth import calibrate


def write_run(directory, name, scale, missing_frame=None):
    run = directory / name
    run.mkdir()
    summary = {"source": f"{name}.mp4", "depth_reference": "optical-axis-meters", "frames": 3}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    rows = []
    csv_rows = ["frame,track_id,measured_m"]
    for frame, meters in enumerate((1, 2, 3)):
        depth = {"meters": meters * scale, "status": "estimated"}
        objects = [{"track_id": 1, "label": "chair", "depth": depth}]
        rows.append({"frame": frame, "detections": objects if frame != missing_frame else []})
        csv_rows.append(f"{frame},1,{meters}")
    (run / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    csv_path = directory / f"{name}.csv"
    csv_path.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
    return {"run": name, "measurements": csv_path.name}


class CalibrationTests(TestCase):
    def test_scale_is_fit_only_and_keeps_missing_holdout_samples(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = dict(fit=[write_run(root, "fit", 1.25)],
                            holdout=[write_run(root, "holdout", 1.25, missing_frame=1)])
            path = root / "calibration.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = calibrate(path)
            self.assertAlmostEqual(report["scale"], 0.8)
            self.assertEqual(report["uncalibrated_holdout"]["within_20_percent"], 0)
            self.assertEqual(report["calibrated_holdout"]["within_20_percent"], 2)
            self.assertEqual(report["calibrated_holdout"]["reference_samples"], 3)
            self.assertIsNone(report["holdout_samples"][1]["scaled_m"])

    def test_same_source_cannot_be_in_both_splits(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            entry = write_run(root, "shared", 1.25)
            path = root / "calibration.json"
            path.write_text(json.dumps(dict(fit=[entry], holdout=[entry])), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different source"):
                calibrate(path)
