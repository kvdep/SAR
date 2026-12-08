import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
CODE_DIR = os.path.join(ROOT, "HTML Визуализация", "код")
EXPERIMENT_DIR = os.path.join(CODE_DIR, "experiments")
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, EXPERIMENT_DIR)

import filters_proposed
import filters_suite
from filter_registry import FilterRegistry
from html_template import HTML_TEMPLATE
import run_extra_methods_ablation
import run_remaining_methods_ablation
import sar_server


class ExtraMethodsPipelineTests(unittest.TestCase):
    def test_all_extra_method_kwargs_have_html_ui_controls(self):
        expected_methods = (
            "tau_p", "ppb_gamma", "guided_nlm", "bilateral", "wavelet_bayes",
            "joint_ftv", "mulog_tv", "sdd_ql", "srad", "restormer",
        )
        registry = FilterRegistry.list_all()
        for fid in expected_methods:
            self.assertIn(fid, registry)
            for key in registry[fid].default_kwargs:
                self.assertIn(f"'{key}' in kw", HTML_TEMPLATE, f"Нет UI-контрола для '{key}' ({fid})")

    def test_remaining_29_methods_cover_all_42_filters_with_extra_and_core(self):
        extra = {c[0] for c in run_extra_methods_ablation.build_extra_method_configs()}
        rem_configs = run_remaining_methods_ablation.build_remaining_method_configs()
        rem = {c[0] for c in rem_configs}
        self.assertEqual(len(rem), 29)
        self.assertTrue(extra.isdisjoint(rem))
        covered = extra | rem | {"raw", "quegan_yu", "mer_extremedeep"}
        self.assertEqual(len(covered), 42)
        new_literature = {"sd_nagao", "gli_rtde", "aitv_sar", "cf_nls_yj", "gr2r_gamma", "rpn_trigamma", "rabasar_dl"}
        self.assertEqual(covered | new_literature, set(FilterRegistry.list_all().keys()))
        keys = [(fid, crop, tuple(sorted(kw.items()))) for fid, _, crop, kw in rem_configs]
        self.assertEqual(len(keys), len(set(keys)))

    def test_extra_methods_execute_in_pipeline_with_float_and_extreme_kwargs(self):
        rng = np.random.default_rng(7)
        vv = rng.gamma(shape=4.4, scale=0.05, size=(48, 48)).astype(np.float32)
        vh = rng.gamma(shape=4.4, scale=0.01, size=(48, 48)).astype(np.float32)

        stages = [
            {"op": "TAU_P", "kwargs": {"radius": 3.0, "h_param": 6.0}},
            {"op": "PPB_GAMMA", "kwargs": {"looks": 2.0, "radius": 2.0, "patch_rad": 0.0, "h_param": 3.0}},
            {"op": "GUIDED_NLM", "kwargs": {"looks": 2.0, "radius": 2.0, "h_param": 2.5}},
            {"op": "BILATERAL", "kwargs": {"d": 5.0, "sigma_color": 0.3, "sigma_space": 6.0}},
            {"op": "WAVELET_BAYES", "kwargs": {"looks": 1.2, "win": 5.0}},
            {"op": "JOINT_FTV", "kwargs": {"alpha": 0.08, "K": 5.0}},
            {"op": "MULOG_TV", "kwargs": {"looks": 2.0, "lambda_tv": 0.25, "n_admm": 2.0}},
            {"op": "SDD_QL", "kwargs": {"lambda_tv": 0.15, "alpha": 0.2, "n_iter": 2.0}},
            {"op": "SRAD", "kwargs": {"n_iter": 5.0, "dt": 0.30, "looks": 2.0}},
            {"op": "RESTORMER", "kwargs": {"patch_size": 24, "overlap": 6}},
        ]
        for stage in stages:
            out_vv, out_vh = sar_server.execute_pipeline(vv, vh, [stage])
            self.assertEqual(out_vv.shape, vv.shape)
            self.assertEqual(out_vh.shape, vh.shape)
            self.assertTrue(np.all(np.isfinite(out_vv)), f"NaN/Inf в {stage['op']}")
            self.assertTrue(np.all(out_vv > 0), f"Неположительные значения в {stage['op']}")

    def test_extra_method_configs_have_no_duplicates_and_ten_methods(self):
        configs = run_extra_methods_ablation.build_extra_method_configs()
        methods = {cfg[0] for cfg in configs}
        self.assertEqual(len(methods), 10)
        keys = [(fid, crop, tuple(sorted(kw.items()))) for fid, _, crop, kw in configs]
        self.assertEqual(len(keys), len(set(keys)))


if __name__ == "__main__":
    unittest.main()
