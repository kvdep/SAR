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
        true_L = 4.4
        # Синтетический тест с известной истиной x=1.0 и известным смещением фильтра c=0.80 => истинный log-MSE = (ln 0.80)^2
        raw = rng.gamma(shape=true_L, scale=1.0 / true_L, size=(128, 128)).astype(np.float32)
        reference = rng.gamma(shape=true_L, scale=1.0 / true_L, size=(128, 128)).astype(np.float32)
        c_bias = 0.80
        filtered = np.full_like(raw, c_bias, dtype=np.float32)

        result = compute_metrics(raw, filtered, looks=true_L, ref2_lin=reference)
        # Точная Beta(L, L) инверсия IQR должна восстанавливать true_L=4.4 с малой статистической ошибкой
        self.assertAlmostEqual(result["looks_est"], true_L, delta=0.35)
        # Независимый оракул: истинный E[(ln(x_hat) - ln(x))^2] = (ln 0.80)^2 = 0.04979
        expected_true_mse = float(np.log(c_bias) ** 2)
        expected_true_rmse = float(np.sqrt(expected_true_mse) * 100.0)
        self.assertAlmostEqual(result["judge2_mse_ln"], expected_true_mse, delta=0.025)
        self.assertAlmostEqual(result["judge2_rmse_pct"], expected_true_rmse, delta=5.0)

        # Точечная проверка согласованности формулы Judge 2 при восстановленном looks_est
        looks = float(result["looks_est"])
        shift = float(special.digamma(looks) - np.log(looks))
        formula_mse = float(np.mean((np.log(reference.astype(np.float64)) - np.log(filtered.astype(np.float64)) - shift) ** 2) - trigamma(looks))
        formula_rmse = float(np.sqrt(max(formula_mse, 0.0)) * 100.0)
        self.assertAlmostEqual(result["judge2_mse_ln"], round(formula_mse, 4), delta=0.002)
        self.assertAlmostEqual(result["judge2_rmse_pct"], round(formula_rmse, 2), delta=0.25)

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
