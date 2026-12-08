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

    def test_merlin_runner_executes_all_unconfounded_configs(self):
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
        tiny_configs = [
            ("fixed_crop_128px_patch_sweep", 1, 0, 8, 64),
            ("full_scene_no_overlap", 16, 0, 0, 32),
            ("overlap_sweep_288px_p256", 8, 7, 12, 8),
        ]
        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(run_filter_ablation, "SCENE_IDS", ("unit",)),
                patch.object(run_filter_ablation, "_merlin_configs", return_value=tiny_configs),
                patch.object(run_filter_ablation, "_load_season_data", return_value=scene_data),
                patch.object(run_filter_ablation, "_metric_values", return_value={"judge1_status": "PASS"}),
                patch.object(run_filter_ablation.FilterRegistry, "get", return_value=fake_filter),
                patch.object(run_filter_ablation.torch.cuda, "is_available", return_value=False),
            ):
                rows = run_filter_ablation.run_merlin_ablation(output_dir, "unit-run", "abc123", "cpu")

        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["run_status"] == "OK" for row in rows))
        self.assertEqual([row["stride_px"] for row in rows], [1, 16, 1])
        self.assertEqual(fake_filter.calls, 4)


if __name__ == "__main__":
    unittest.main()
