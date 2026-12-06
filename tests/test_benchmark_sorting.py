import csv
import os
import tempfile
import unittest

from benchmark_sorting import export_benchmark_csv, prepare_benchmark_rows, sort_benchmark_items


class BenchmarkSortingTests(unittest.TestCase):
    def setUp(self):
        self.results = {
            "nonpass_low_error": {"name": "nonpass", "judge1_status": "UNDER_SMOOTH", "judge2_rmse_pct": 1.0, "judge2_mse_ln": 0.01},
            "pass_high_error": {"name": "pass high", "judge1_status": "PASS", "judge2_rmse_pct": 9.0, "judge2_mse_ln": 0.5},
            "pass_low_mse": {"name": "pass low MSE", "judge1_status": "PASS", "judge2_rmse_pct": 2.0, "judge2_mse_ln": 0.04},
            "pass_same_rmse": {"name": "pass same RMSE", "judge1_status": "PASS", "judge2_rmse_pct": 2.0, "judge2_mse_ln": 0.03},
        }

    def test_verdict_then_rmse_then_mse_order(self):
        ids = [fid for fid, _ in sort_benchmark_items(self.results)]
        self.assertEqual(ids, ["pass_same_rmse", "pass_low_mse", "pass_high_error", "nonpass_low_error"])

    def test_missing_metric_is_blank_and_headers_start_with_sort_priority(self):
        rows = prepare_benchmark_rows({"missing": {"judge1_status": "PASS"}})
        self.assertEqual(rows[0][1:4], ["Вердикт Судьи 1", "Судья 2: RMSE (%)", "Судья 2: MSE_ln"])
        self.assertEqual(rows[0][4], "Скорость (с)")
        self.assertEqual(rows[1][1:4], ["PASS", "", ""])

    def test_speed_is_the_first_tiebreaker_after_mse(self):
        results = {
            "slow_low_bias": {
                "judge1_status": "PASS", "judge2_rmse_pct": 1.0, "judge2_mse_ln": 0.01,
                "speed_sec": 9.0, "judge1_bias_db": 0.0,
            },
            "fast_high_bias": {
                "judge1_status": "PASS", "judge2_rmse_pct": 1.0, "judge2_mse_ln": 0.01,
                "speed_sec": 1.0, "judge1_bias_db": 1.0,
            },
        }
        ids = [fid for fid, _ in sort_benchmark_items(results)]
        self.assertEqual(ids, ["fast_high_bias", "slow_low_bias"])

    def test_csv_retains_calculated_precision(self):
        source = {"x": {"judge1_status": "PASS", "judge2_rmse_pct": 2.123456789, "judge2_mse_ln": 0.0456789123}}
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "metrics.csv")
            rows = export_benchmark_csv(source, path)
            with open(path, encoding="utf-8-sig", newline="") as handle:
                disk_rows = list(csv.reader(handle))
        self.assertEqual(rows, disk_rows)
        self.assertEqual(float(disk_rows[1][2]), source["x"]["judge2_rmse_pct"])
        self.assertEqual(float(disk_rows[1][3]), source["x"]["judge2_mse_ln"])


if __name__ == "__main__":
    unittest.main()
