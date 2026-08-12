from __future__ import annotations

import csv
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


try:
    import PIL  # noqa: F401

    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


def load_semantic_module():
    path = Path(__file__).resolve().parents[1] / "sam3" / "run_sam3_semantic_sei.py"
    spec = importlib.util.spec_from_file_location("sam3_semantic_sei", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the SAM3 semantic module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(PIL_AVAILABLE, "Pillow is required for semantic tests")
class SemanticSEITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.semantic = load_semantic_module()

    def test_semantic_metrics_from_synthetic_masks(self) -> None:
        height, width = 12, 16
        valid = np.ones((height, width), dtype=bool)
        upper = self.semantic.make_upper_mask(height, width) & valid
        lower = self.semantic.make_lower_mask(height, width) & valid
        sky = np.zeros_like(valid)
        sky[:3, :] = True
        boundary = np.zeros_like(valid)
        boundary[:, :3] = True
        boundary[:, -3:] = True
        ground = np.zeros_like(valid)
        ground[height // 2 :, 5:11] = True
        canopy = np.zeros_like(valid)
        canopy[2:5, 6:10] = True

        metrics = self.semantic.compute_semantic_metrics(
            masks={"sky": sky, "boundary": boundary, "ground": ground, "canopy": canopy},
            valid_mask=valid,
            upper_mask=upper,
            lower_mask=lower,
            continuity_threshold=0.20,
            strip_width=2,
            road_center_window=0.60,
            ground_column_threshold=0.12,
            ground_width_denominator="image",
        )
        for field in ("R_sky", "R_boundary", "R_continuity", "R_HW", "R_canopy"):
            self.assertTrue(np.isfinite(metrics[field]))
            self.assertGreaterEqual(metrics[field], 0.0)
        self.assertLessEqual(metrics["R_sky"], 1.0)
        self.assertLessEqual(metrics["R_boundary"], 1.0)
        self.assertLessEqual(metrics["R_continuity"], 1.0)
        self.assertLessEqual(metrics["R_canopy"], 1.0)

    def test_percentile_normalization_writes_zero_to_ten_sei(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            raw_csv = root / "raw.csv"
            final_csv = root / "final.csv"
            writer = self.semantic.CsvAppendWriter(raw_csv, self.semantic.RAW_CSV_FIELDS)
            for index, value in enumerate((0.1, 0.5, 0.9), start=1):
                row = {field: "" for field in self.semantic.RAW_CSV_FIELDS}
                row.update(
                    {
                        "image_name": f"sample_{index}.png",
                        "status": "success",
                        "P_sky_upper": 1.0 - value,
                        "R_sky": value,
                        "R_boundary": value,
                        "R_continuity": value,
                        "R_HW": value,
                        "R_canopy": value,
                    }
                )
                writer.append(row)
            self.semantic.normalize_raw_csv(raw_csv, final_csv, 1.0, 99.0)
            with final_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            values = [float(row["semantic_SEI_0_10"]) for row in rows]
            self.assertTrue(all(0.0 <= value <= 10.0 for value in values))
            self.assertLess(values[0], values[1])
            self.assertLess(values[1], values[2])


if __name__ == "__main__":
    unittest.main()
