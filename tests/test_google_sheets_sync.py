import os
import tempfile
import unittest

from google_sheets_sync import _column_name, _format_requests, load_csv_rows, verify_sheet_values


class GoogleSheetsSyncTests(unittest.TestCase):
    def test_column_names(self):
        self.assertEqual([_column_name(i) for i in (1, 26, 27, 52, 53)], ["A", "Z", "AA", "AZ", "BA"])

    def test_csv_numeric_values_and_blank_cells_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "rows.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as handle:
                handle.write("label,value,blank\nPASS,1.23456789,\n")
            rows = load_csv_rows(path)
        self.assertEqual(rows, [["label", "value", "blank"], ["PASS", 1.23456789, ""]])
        self.assertEqual(verify_sheet_values(rows, [["label", "value", "blank"], ["PASS", 1.23456789]]), (2, 6))

    def test_readback_mismatch_is_not_silently_accepted(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_sheet_values([["name", 2.0]], [["name", 2.1]])

    def test_ablation_headers_get_typed_number_formats_and_verdict_color(self):
        rows = [[
            "patch_size_requested", "judge1_status", "judge2_rmse_pct_mean",
            "judge2_mse_ln_mean", "judge1_pass_rate", "elapsed_seconds_mean",
        ], [256, "PASS", 3.14, 0.098765, 0.75, 1.234567]]
        requests = _format_requests(12, "Абляция MERLIN — сводка", rows)
        formats = {}
        for request in requests:
            cell_request = request.get("repeatCell", {})
            fmt = cell_request.get("cell", {}).get("userEnteredFormat", {}).get("numberFormat")
            if fmt:
                col = cell_request["range"]["startColumnIndex"]
                formats[col] = fmt["pattern"]
        self.assertEqual(formats, {0: "0", 2: "0.00", 3: "0.0000", 4: "0.0%", 5: "0.0000"})
        status_column = 1
        self.assertTrue(any(
            request.get("addConditionalFormatRule", {}).get("rule", {}).get("ranges", [{}])[0].get("startColumnIndex") == status_column
            for request in requests
        ))


if __name__ == "__main__":
    unittest.main()
