import unittest

from benchmark_sorting import prepare_benchmark_rows
from execute_sheet_update import prepare_rows


class SheetPayloadTests(unittest.TestCase):
    def test_sheet_rows_share_order_and_preserve_full_precision_values(self):
        results = {
            "b": {"name": "B", "judge1_status": "UNDER_SMOOTH", "judge2_rmse_pct": 4.123456, "judge2_mse_ln": 0.12345678},
            "a": {"name": "A", "judge1_status": "PASS", "judge2_rmse_pct": 4.123455, "judge2_mse_ln": 0.12345679},
        }
        expected = prepare_benchmark_rows(results)
        self.assertEqual(prepare_rows(results), expected)
        self.assertEqual(expected[1][0], "A")
        self.assertEqual(expected[1][2], 4.123455)
        self.assertEqual(expected[1][3], 0.12345679)


if __name__ == "__main__":
    unittest.main()
