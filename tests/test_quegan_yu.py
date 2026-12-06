import os
import sys
import unittest

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "HTML Визуализация", "код"))
import filters_proposed


class QueganYuTests(unittest.TestCase):
    def test_absent_stack_is_identity(self):
        image = np.arange(1, 21, dtype=np.float32).reshape(4, 5)
        result = filters_proposed._apply_quegan_yu_1ch(image, None, win=7)
        np.testing.assert_array_equal(result, image)

    def test_one_selected_target_date_is_identity(self):
        stack = np.stack([
            np.full((5, 6), 2.0, dtype=np.float32),
            np.arange(1, 31, dtype=np.float32).reshape(5, 6),
            np.full((5, 6), 4.0, dtype=np.float32),
        ])
        result = filters_proposed._apply_quegan_yu_1ch(
            stack[1], stack, win=3, temporal_count=1, temporal_target_index=1
        )
        np.testing.assert_allclose(result, stack[1], rtol=1e-6, atol=1e-6)

    def test_full_formula_and_target_anchored_selection(self):
        stack = np.array([
            [[1, 2, 4], [2, 3, 5], [4, 5, 8]],
            [[2, 3, 6], [3, 6, 9], [6, 9, 12]],
            [[4, 5, 8], [5, 8, 12], [8, 12, 16]],
        ], dtype=np.float32)
        target = stack[1].astype(np.float64)
        means = [ndimage.uniform_filter(frame.astype(np.float64), size=3, mode="reflect") for frame in stack]
        expected = means[1] * np.mean(np.stack([stack[0] / means[0], stack[1] / means[1]]), axis=0)
        result = filters_proposed._apply_quegan_yu_1ch(
            stack[1], stack, win=3, temporal_count=2, temporal_target_index=1
        )
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_temporal_positions_preserve_original_date_order_after_holdout(self):
        selected = filters_proposed._select_temporal_indices(
            count=3, target_index=1, temporal_count=2, temporal_positions=[0, 1, 3]
        )
        self.assertEqual(selected, [0, 1])
        with self.assertRaises(ValueError):
            filters_proposed._select_temporal_indices(
                count=3, target_index=1, temporal_count=2, temporal_positions=[0, 1]
            )

    def test_invalid_window_and_count_raise(self):
        image = np.ones((3, 3), dtype=np.float32)
        with self.assertRaises(ValueError):
            filters_proposed._apply_quegan_yu_1ch(image, np.stack([image]), win=2)
        with self.assertRaises(ValueError):
            filters_proposed._apply_quegan_yu_1ch(image, np.stack([image]), temporal_count=-1)


if __name__ == "__main__":
    unittest.main()
