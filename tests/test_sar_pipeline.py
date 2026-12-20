import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

CODE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "HTML Визуализация", "код")
sys.path.insert(0, CODE_DIR)
import filters_proposed
import filters_suite
import sar_server
from filter_registry import FilterRegistry


class SarPipelineTests(unittest.TestCase):
    def test_temporal_methods_are_registered_for_pipeline(self):
        self.assertIn("quegan_yu", FilterRegistry.list_all())
        self.assertTrue(sar_server.pipeline_requires_temporal_stack([{"op": "quegan_yu", "kwargs": {}}]))
        self.assertFalse(sar_server.pipeline_requires_temporal_stack([{"op": "lee", "kwargs": {}}]))

    def test_qy_pipeline_keeps_selected_frame_when_count_is_one(self):
        stack_vv = np.stack([
            np.full((6, 8), 1.0, dtype=np.float32),
            np.arange(1, 49, dtype=np.float32).reshape(6, 8),
            np.full((6, 8), 3.0, dtype=np.float32),
            np.full((6, 8), 4.0, dtype=np.float32),
        ])
        stack_vh = stack_vv * 0.5
        out_vv, out_vh = sar_server.execute_pipeline(
            stack_vv[1], stack_vh[1],
            [{"op": "quegan_yu", "kwargs": {"win": 7, "temporal_count": 1}}],
            temporal_stack_vv=stack_vv,
            temporal_stack_vh=stack_vh,
            temporal_target_index=1,
        )
        np.testing.assert_allclose(out_vv, stack_vv[1], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_vh, stack_vh[1], rtol=1e-6, atol=1e-6)

    def test_pipeline_withholds_next_season_for_judge2(self):
        seasons = {
            "winter_vv": np.full((6, 8), 1.0, dtype=np.float32),
            "winter_vh": np.full((6, 8), 0.5, dtype=np.float32),
            "spring_vv": np.full((6, 8), 2.0, dtype=np.float32),
            "spring_vh": np.full((6, 8), 1.0, dtype=np.float32),
            "summer_vv": np.full((6, 8), 3.0, dtype=np.float32),
            "summer_vh": np.full((6, 8), 1.5, dtype=np.float32),
            "autumn_vv": np.full((6, 8), 4.0, dtype=np.float32),
            "autumn_vh": np.full((6, 8), 2.0, dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "seasons.npz")
            np.savez(path, **seasons)
            sar_server._TEMPORAL_ARRAY_CACHE.pop("holdout_test", None)
            names, stack_vv, stack_vh, target_index, ref2_vv, temporal_positions, ref2_vh = sar_server.load_pipeline_temporal_stack(
                "holdout_test", SimpleNamespace(seasons_file=path), "spring",
                seasons["spring_vv"], seasons["spring_vh"],
            )
            try:
                self.assertEqual(names, ["winter", "spring", "autumn"])
                self.assertEqual(target_index, 1)
                self.assertEqual(temporal_positions, [0, 1, 3])
                self.assertNotIn("summer", names)
                np.testing.assert_array_equal(ref2_vv, seasons["summer_vv"])
                np.testing.assert_array_equal(ref2_vh, seasons["summer_vh"])
                np.testing.assert_array_equal(stack_vv[target_index], seasons["spring_vv"])
                np.testing.assert_array_equal(stack_vh[target_index], seasons["spring_vh"])
            finally:
                sar_server._TEMPORAL_ARRAY_CACHE.pop("holdout_test", None)


if __name__ == "__main__":
    unittest.main()
