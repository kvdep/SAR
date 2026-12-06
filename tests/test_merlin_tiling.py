import os
import sys
import unittest

import numpy as np
import torch
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "HTML Визуализация", "код"))
import filters_suite


class Identity(torch.nn.Module):
    def forward(self, tensor):
        return tensor


class MerlinTilingTests(unittest.TestCase):
    def test_tile_count_covers_non_square_and_padded_shapes(self):
        self.assertEqual(filters_suite.estimate_dl_tile_count((12, 20), 16, 4), 2)
        self.assertEqual(filters_suite.estimate_dl_tile_count((8, 10), 32, 0), 1)

    def test_identity_model_reconstructs_image_across_tiles(self):
        image = np.linspace(0.1, 0.9, 12 * 20, dtype=np.float32).reshape(12, 20)
        result = filters_suite._run_dl_tiled(Identity(), image, patch_size=16, overlap=4)
        expected = np.clip(image, float(np.min(image)), float(np.percentile(image, 99.5)))
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)

    def test_invalid_overlap_and_tile_budget_raise_before_inference(self):
        image = np.ones((400, 400), dtype=np.float32)
        with self.assertRaises(ValueError):
            filters_suite._run_dl_tiled(Identity(), image, patch_size=8, overlap=8)
        with self.assertRaisesRegex(ValueError, "тайлов"):
            filters_suite._run_dl_tiled(Identity(), image, patch_size=8, overlap=0, max_tiles=10)

    def test_registered_merlin_filter_forwards_patch_kwargs(self):
        image = np.ones((4, 4), dtype=np.float32)
        calls = []

        def fake_tiled(model, img, **kwargs):
            calls.append(kwargs)
            return img.copy()

        with patch.object(filters_suite, "get_model", return_value=Identity()):
            with patch.object(filters_suite, "_run_dl_tiled", side_effect=fake_tiled):
                filters_suite.filter_merlin_extremedeep(image, image, patch_size=96, overlap=17)

        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call["patch_size"] == 96 and call["overlap"] == 17 for call in calls))


if __name__ == "__main__":
    unittest.main()
