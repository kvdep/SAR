import os
import sys
import unittest

import numpy as np
from scipy import special

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "HTML Визуализация", "код"))
from filter_registry import compute_metrics, estimate_looks_from_var, trigamma
from metrics_methodology import get_methodology_rows


class MetricCalculationTests(unittest.TestCase):
    def test_judge2_log_mse_and_rmse_match_definition(self):
        rng = np.random.default_rng(20261207)
        raw = rng.gamma(shape=4.4, scale=1.0 / 4.4, size=(48, 52)).astype(np.float32)
        reference = rng.gamma(shape=4.4, scale=1.0 / 4.4, size=(48, 52)).astype(np.float32)
        filtered = (raw * 0.93 + 0.02).astype(np.float32)

        result = compute_metrics(raw, filtered, looks=4.4, ref2_lin=reference)
        diff = np.log(raw.astype(np.float64)) - np.log(reference.astype(np.float64))
        sigma_diff = float(np.percentile(diff, 75) - np.percentile(diff, 25)) / 1.34896
        looks = max(0.8, min(estimate_looks_from_var((sigma_diff ** 2) / 2.0), 30.0))
        shift = float(special.digamma(looks) - np.log(looks))
        expected_mse = float(np.mean((np.log(reference) - np.log(filtered) - shift) ** 2) - trigamma(looks))
        expected_rmse = float(np.sqrt(max(expected_mse, 0.0)) * 100.0)

        self.assertEqual(result["judge2_mse_ln"], round(expected_mse, 4))
        self.assertEqual(result["judge2_rmse_pct"], round(expected_rmse, 2))

    def test_sheets_methodology_rmse_formula_matches_implementation(self):
        rows = get_methodology_rows()
        rmse_row = next(row for row in rows if row[0] == "Судья 2: RMSE (%)")
        self.assertEqual(rmse_row[1], "RMSE(%) = 100 * sqrt(max(MSE_ln, 0))")

    def test_bias_uses_mean_ratio_in_db(self):
        raw = np.full((12, 12), 2.0, dtype=np.float32)
        filtered = np.full((12, 12), 1.8, dtype=np.float32)
        result = compute_metrics(raw, filtered)
        expected = 10.0 * np.log10(float(np.mean(raw / filtered)))
        self.assertEqual(result["judge1_bias_db"], round(float(expected), 3))


if __name__ == "__main__":
    unittest.main()
