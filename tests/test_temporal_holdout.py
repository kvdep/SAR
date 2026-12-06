import os
import sys
import unittest

CODE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "HTML Визуализация", "код")
sys.path.insert(0, CODE_DIR)
from temporal_holdout import split_temporal_holdout


class TemporalHoldoutTests(unittest.TestCase):
    def test_next_available_season_is_excluded_and_kept_as_reference(self):
        included, reference = split_temporal_holdout(
            ["winter", "spring", "summer", "autumn"], "spring"
        )
        self.assertEqual(included, ["winter", "spring", "autumn"])
        self.assertEqual(reference, "summer")

    def test_holdout_wraps_chronologically_and_keeps_target(self):
        included, reference = split_temporal_holdout(
            ["winter", "spring", "summer", "autumn"], "autumn"
        )
        self.assertEqual(included, ["spring", "summer", "autumn"])
        self.assertEqual(reference, "winter")

    def test_missing_next_season_uses_next_available_chronological_date(self):
        included, reference = split_temporal_holdout(["winter", "spring", "autumn"], "spring")
        self.assertEqual(included, ["winter", "spring"])
        self.assertEqual(reference, "autumn")

    def test_missing_target_or_single_date_has_no_reference(self):
        self.assertEqual(split_temporal_holdout(["spring"], "spring"), (["spring"], None))
        self.assertEqual(split_temporal_holdout(["spring", "summer"], "custom"), (["spring", "summer"], None))
        self.assertEqual(split_temporal_holdout(["winter", "spring", "custom"], "custom"), (["winter", "spring", "custom"], None))

    def test_duplicate_seasons_are_rejected(self):
        with self.assertRaises(ValueError):
            split_temporal_holdout(["spring", "spring"], "spring")


if __name__ == "__main__":
    unittest.main()
