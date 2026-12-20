import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
CODE_DIR = os.path.join(ROOT, "HTML Визуализация", "код")
sys.path.insert(0, CODE_DIR)

import filters_suite
from filter_registry import FilterRegistry
from html_template import HTML_TEMPLATE
import sar_server


class Literature315MethodsTests(unittest.TestCase):
    LITERATURE_IDS = (
        "sd_nagao",
        "gli_rtde",
        "aitv_sar",
        "cf_nls_yj",
        "gr2r_gamma",
        "rpn_trigamma",
        "rabasar_dl",
    )

    def test_all_seven_literature_methods_registered_with_html_controls(self):
        registry = FilterRegistry.list_all()
        self.assertEqual(len(registry), 49)
        for fid in self.LITERATURE_IDS:
            self.assertIn(fid, registry)
            for key in registry[fid].default_kwargs:
                self.assertIn(f"'{key}' in kw", HTML_TEMPLATE, f"Нет UI-контрола для '{key}' ({fid})")

    def test_all_seven_methods_execute_and_preserve_positivity(self):
        rng = np.random.default_rng(19)
        vv = rng.gamma(shape=4.4, scale=0.05, size=(48, 48)).astype(np.float32)
        vh = rng.gamma(shape=4.4, scale=0.015, size=(48, 48)).astype(np.float32)
        stack_vv = np.stack([vv, rng.gamma(shape=4.4, scale=0.05, size=(48, 48)).astype(np.float32), vv * 1.05], axis=0)
        stack_vh = np.stack([vh, rng.gamma(shape=4.4, scale=0.015, size=(48, 48)).astype(np.float32), vh * 1.05], axis=0)

        cases = [
            ("sd_nagao", {"looks": 4.4, "alpha_sig": 0.20, "dist_type": "hellinger", "win": 5}),
            ("sd_nagao", {"looks": 4.4, "alpha_sig": 0.05, "dist_type": "kl", "win": 7}),
            ("gli_rtde", {"n_iter": 10, "dt": 0.20, "gamma_damp": 3.0, "nu": 1.5, "edge_k": 0.15}),
            ("aitv_sar", {"lambda_tv": 0.35, "alpha_ai": 0.30, "n_admm": 6, "looks": 4.4}),
            ("cf_nls_yj", {"looks": 4.4, "n_iter": 2, "patch_size": 5, "radius": 4, "k_sim": 8}),
            ("gr2r_gamma", {"patch_size": 32, "overlap": 8, "alpha_split": 0.15, "mc_samples": 2}),
            ("rpn_trigamma", {"patch_size": 32, "overlap": 8}),
        ]
        for fid, kw in cases:
            out_vv, out_vh = FilterRegistry.get(fid).execute(vv, vh, **kw)
            self.assertEqual(out_vv.shape, vv.shape, fid)
            self.assertEqual(out_vh.shape, vh.shape, fid)
            self.assertTrue(np.all(np.isfinite(out_vv)), f"NaN/Inf in {fid}")
            self.assertTrue(np.all(out_vv > 0), f"Non-positive output in {fid}")

        out_r_vv, out_r_vh = FilterRegistry.get("rabasar_dl").execute(
            vv, vh,
            temporal_stack_vv=stack_vv,
            temporal_stack_vh=stack_vh,
            temporal_target_index=0,
            temporal_count=0,
            blend_super=0.25,
        )
        self.assertEqual(out_r_vv.shape, vv.shape)
        self.assertTrue(np.all(np.isfinite(out_r_vv)) and np.all(out_r_vv > 0))
        self.assertTrue(np.all(np.isfinite(out_r_vh)) and np.all(out_r_vh > 0))

    def test_rabasar_dl_respects_temporal_holdout_in_pipeline(self):
        rng = np.random.default_rng(23)
        vv = rng.gamma(shape=4.4, scale=0.05, size=(32, 32)).astype(np.float32)
        vh = rng.gamma(shape=4.4, scale=0.015, size=(32, 32)).astype(np.float32)
        stack_vv = np.stack([vv, vv * 1.1, vv * 0.9], axis=0)
        stack_vh = np.stack([vh, vh * 1.1, vh * 0.9], axis=0)

        self.assertTrue(sar_server.pipeline_requires_temporal_stack([{"op": "RABASAR_DL", "kwargs": {}}]))
        out_m1_vv, _ = sar_server.execute_pipeline(
            vv, vh, [{"op": "RABASAR_DL", "kwargs": {"temporal_count": 1}}],
            temporal_stack_vv=stack_vv, temporal_stack_vh=stack_vh, temporal_target_index=0,
        )
        # При M=1 RABASAR-DL корректно падает в однокадровый SD-Nagao (повышает ENL и сохраняет среднее)
        self.assertEqual(out_m1_vv.shape, vv.shape)
        self.assertTrue(np.all(np.isfinite(out_m1_vv)) and float(out_m1_vv.min()) > 0.0)
        enl_in = float(np.mean(vv) ** 2 / np.var(vv))
        enl_out = float(np.mean(out_m1_vv) ** 2 / np.var(out_m1_vv))
        self.assertGreater(enl_out, enl_in * 1.2)
        self.assertAlmostEqual(float(np.mean(out_m1_vv)) / float(np.mean(vv)), 1.0, delta=0.10)


if __name__ == "__main__":
    unittest.main()
