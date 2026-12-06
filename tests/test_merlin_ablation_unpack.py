import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
CODE_DIR = os.path.join(ROOT, "HTML Визуализация", "код")
EXPERIMENT_DIR = os.path.join(CODE_DIR, "experiments")
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, EXPERIMENT_DIR)

import run_filter_ablation


class MerlinAblationUnpackTests(unittest.TestCase):
    def test_summarize_skips_blank_csv_metrics_but_keeps_negative_values(self):
        summary = run_filter_ablation._summarize(
            [{
                "scene_id": "unit", "run_status": "OK",
                "judge2_rmse_pct": "", "judge2_mse_ln": "-0.0125",
            }],
            ("scene_id",),
        )[0]

        self.assertIsNone(summary["judge2_rmse_pct_mean"])
        self.assertEqual(summary["judge2_mse_ln_mean"], -0.0125)

    def test_merlin_runner_accepts_temporal_holdout_bundle(self):
        image = np.arange(16 * 16, dtype=np.float32).reshape(16, 16) + 1
        temporal = np.stack((image, image, image))
        scene_data = (
            None, image, image, None, None,
            ("winter", "spring", "autumn"), temporal, temporal, 1, "summer", [0, 1, 3],
        )

        class FakeFilter:
            def __init__(self):
                self.calls = 0

            def execute(self, vv, vh, **kwargs):
                self.calls += 1
                return vv.copy(), vh.copy()

        fake_filter = FakeFilter()
        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(run_filter_ablation, "SCENE_IDS", ("unit",)),
                patch.object(run_filter_ablation, "MERLIN_MICRO_PATCHES", ()),
                patch.object(run_filter_ablation, "MERLIN_SMALL_PATCHES", (1,)),
                patch.object(run_filter_ablation, "MERLIN_FULL_PATCHES", (1,)),
                patch.object(run_filter_ablation, "MERLIN_OVERLAPS", (0,)),
                patch.object(run_filter_ablation, "SMALL_CROP_SIZE", 8),
                patch.object(run_filter_ablation, "OVERLAP_CROP_SIZE", 8),
                patch.object(run_filter_ablation, "_load_spring_data", return_value=scene_data),
                patch.object(run_filter_ablation, "_metric_values", return_value={"judge1_status": "PASS"}),
                patch.object(run_filter_ablation.FilterRegistry, "get", return_value=fake_filter),
                patch.object(run_filter_ablation.torch.cuda, "is_available", return_value=False),
            ):
                rows = run_filter_ablation.run_merlin_ablation(output_dir, "unit-run", "abc123", "cpu")

        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["run_status"] == "OK" for row in rows))
        self.assertEqual(fake_filter.calls, 4)

    def test_micro_sweep_preserves_existing_metrics_and_row_provenance(self):
        image = np.arange(16 * 16, dtype=np.float32).reshape(16, 16) + 1
        temporal = np.stack((image, image, image))
        scene_data = (
            None, image, image, None, None,
            ("winter", "spring", "autumn"), temporal, temporal, 1, "summer", [0, 1, 3],
        )

        class FakeFilter:
            def execute(self, vv, vh, **kwargs):
                return vv.copy(), vh.copy()

        existing = [{
            "run_id": "source-run", "git_commit": "old-commit", "scene_id": "unit",
            "scope": "small_crop_128px", "patch_size_requested": 8, "judge2_rmse_pct": "12.5",
        }]
        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(run_filter_ablation, "SCENE_IDS", ("unit",)),
                patch.object(run_filter_ablation, "MERLIN_MICRO_PATCHES", (1, 2)),
                patch.object(run_filter_ablation, "MICRO_CROP_SIZE", 8),
                patch.object(run_filter_ablation, "_load_spring_data", return_value=scene_data),
                patch.object(run_filter_ablation, "_metric_values", return_value={"judge1_status": "PASS"}),
                patch.object(run_filter_ablation.FilterRegistry, "get", return_value=FakeFilter()),
                patch.object(run_filter_ablation.torch.cuda, "is_available", return_value=False),
            ):
                rows = run_filter_ablation.run_merlin_micro_ablation(
                    output_dir, "new-run", "new-commit", "cpu", existing
                )

        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["run_id"], "source-run")
        self.assertEqual(rows[0]["judge2_rmse_pct"], "12.5")
        self.assertEqual([(row["run_id"], row["git_commit"]) for row in rows[1:]], [
            ("new-run", "new-commit"), ("new-run", "new-commit")
        ])


if __name__ == "__main__":
    unittest.main()
