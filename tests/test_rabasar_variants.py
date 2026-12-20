# -*- coding: utf-8 -*-
"""Юнит-тесты обобщённого модуля RABASAR (`rabasar_variants.py`) и сети `SAR_Ratio_RPN_ConvNeXt`."""
import math
import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
CODE_DIR = os.path.join(ROOT, "HTML Визуализация", "код")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import filters_suite
import filters_literature_315 as flit
import models
import rabasar_variants as rv
import train_all_model_weights as tamw


class RabasarVariantsTests(unittest.TestCase):
    def setUp(self):
        self._orig_flit = flit.device
        self._orig_suite = filters_suite.device
        flit.device = torch.device("cpu")
        filters_suite.device = torch.device("cpu")

    def tearDown(self):
        flit.device = self._orig_flit
        filters_suite.device = self._orig_suite

    def test_folds_strictly_disjoint(self):
        fa = set(tamw.FOLD_A_TRAIN)
        fb = set(tamw.FOLD_B_TRAIN)
        self.assertTrue(fa.isdisjoint(fb))
        self.assertEqual(fa | fb, set(tamw.ALL_SCENES))

    def test_ratio_rpn_v2_const_and_scale_invariants(self):
        net = models.SAR_Ratio_RPN_ConvNeXt(dim=32, depth=2, kernel_size=5).eval()
        const = torch.full((2, 1, 32, 32), 0.25, dtype=torch.float32)
        sig = torch.full((2, 1, 1, 1), 0.42, dtype=torch.float32)
        with torch.no_grad():
            out_c = net(const, sig)
        self.assertLess(float((out_c - const).abs().max().item()), 1e-5)

        rng = np.random.default_rng(7)
        y = torch.from_numpy(rng.gamma(4.4, 1.0 / 4.4, size=(1, 1, 48, 48)).astype(np.float32) * 0.2)
        s1 = torch.full((1, 1, 1, 1), 0.42)
        with torch.no_grad():
            o1 = net(y, s1)
            o25 = net(y * 25.0, s1)
        rel = float(((o25 / 25.0 - o1).abs() / torch.clamp(o1, min=1e-6)).mean().item())
        self.assertLess(rel, 1e-4)

    def test_ratio_noise_stats_ordering(self):
        _, v_am2, l_am2 = rv.ratio_noise_stats(4.4, 2.0, "am")
        _, v_am3, l_am3 = rv.ratio_noise_stats(4.4, 3.0, "am")
        _, v_loo3, l_loo3 = rv.ratio_noise_stats(4.4, 3.0, "loo")
        self.assertLess(v_am2, v_am3)
        self.assertLess(v_am3, v_loo3)
        self.assertGreater(l_am2, l_am3)
        self.assertGreater(l_am3, l_loo3)

    def test_tiled_sd_nagao_matches_full_frame(self):
        rng = np.random.default_rng(11)
        img = rng.gamma(4.4, 0.05 / 4.4, size=(96, 96)).astype(np.float32)
        full = flit._apply_sd_nagao_1ch(img, looks=4.4, win=5)
        tiled = rv._sd_nagao_tiled_1ch(img, looks=4.4, win=5, tile_size=48)
        np.testing.assert_allclose(tiled, full, rtol=1e-5, atol=1e-6)

    def test_bwam_glr_rejects_strong_change_in_super_image(self):
        rng = np.random.default_rng(19)
        base = np.full((64, 64), 0.20, dtype=np.float32)
        changed = base.copy()
        changed[16:48, 16:48] = 0.02  # -10 dB drop (fire scar)
        f0 = changed * rng.gamma(4.4, 1.0 / 4.4, size=(64, 64)).astype(np.float32)
        f1 = base * rng.gamma(4.4, 1.0 / 4.4, size=(64, 64)).astype(np.float32)
        f2 = base * rng.gamma(4.4, 1.0 / 4.4, size=(64, 64)).astype(np.float32)

        sup_am, _ = rv.build_super_image(f0, [f0, f1, f2], t_idx=0, super_mode="am")
        sup_bw, _ = rv.build_super_image(f0, [f0, f1, f2], t_idx=0, super_mode="bwam_glr", glr_thresh=1.5)
        # Inside scar: BWAM should stay much closer to true 0.02 than AM (~0.14)!
        self.assertLess(float(np.mean(sup_bw[20:44, 20:44])), 0.05)
        self.assertGreater(float(np.mean(sup_am[20:44, 20:44])), 0.11)

    def test_all_classical_modes_and_rulog_execute_cleanly(self):
        rng = np.random.default_rng(31)
        st_vv = [rng.gamma(4.4, 0.08 / 4.4, size=(48, 48)).astype(np.float32) for _ in range(3)]
        st_vh = [rng.gamma(4.4, 0.02 / 4.4, size=(48, 48)).astype(np.float32) for _ in range(3)]
        for sm in ("am", "loo", "bwam_glr", "bwam_joint", "median"):
            for rd in ("sd_nagao", "bilateral", "rulog_admm"):
                ovv, ovh = rv.apply_rabasar_variant(
                    st_vv[0], st_vh[0],
                    temporal_stack_vv=st_vv, temporal_stack_vh=st_vh,
                    temporal_target_index=0, super_mode=sm, blend_super=0.0,
                    ratio_denoiser=rd, target_device=torch.device("cpu"),
                )
                self.assertEqual(ovv.shape, (48, 48))
                self.assertTrue(np.all(np.isfinite(ovv)) and np.all(ovv > 0))
                self.assertTrue(np.all(np.isfinite(ovh)) and np.all(ovh > 0))

    def test_single_date_fallback_filters_instead_of_identity(self):
        rng = np.random.default_rng(41)
        vv = rng.gamma(4.4, 0.08 / 4.4, size=(48, 48)).astype(np.float32)
        vh = rng.gamma(4.4, 0.02 / 4.4, size=(48, 48)).astype(np.float32)
        ovv, _ = rv.apply_rabasar_variant(vv, vh, temporal_stack_vv=[vv], temporal_stack_vh=[vh], single_date_fallback=True)
        self.assertGreater(float(np.mean(np.abs(ovv - vv))), 1e-3)

    def test_log_denoisers_and_registry_plugins_execute_and_preserve_constants(self):
        rng = np.random.default_rng(55)
        st_vv = [rng.gamma(4.4, 0.10 / 4.4, size=(48, 48)).astype(np.float32) for _ in range(3)]
        st_vh = [rng.gamma(4.4, 0.03 / 4.4, size=(48, 48)).astype(np.float32) for _ in range(3)]
        const_st = [np.full((48, 48), 0.12, dtype=np.float32) for _ in range(3)]

        for rd in ("log_guided", "log_nlm", "log_wavelet_bayes", "enhanced_lee", "gamma_map", "joint_ftv", "j_inv_lee"):
            ovv, ovh = rv.apply_rabasar_variant(
                st_vv[0], st_vh[0],
                temporal_stack_vv=st_vv, temporal_stack_vh=st_vh,
                temporal_target_index=0, super_mode="loo", blend_super=0.0,
                ratio_denoiser=rd, ratio_bias_correct=True, target_device=torch.device("cpu"),
            )
            self.assertEqual(ovv.shape, (48, 48))
            self.assertTrue(np.all(np.isfinite(ovv)) and np.all(ovv > 0), f"{rd} non-finite/non-positive VV")
            self.assertTrue(np.all(np.isfinite(ovh)) and np.all(ovh > 0), f"{rd} non-finite/non-positive VH")

            cvv, _ = rv.apply_rabasar_variant(
                const_st[0], const_st[0],
                temporal_stack_vv=const_st, temporal_stack_vh=const_st,
                temporal_target_index=0, super_mode="am", blend_super=0.0,
                ratio_denoiser=rd, target_device=torch.device("cpu"),
            )
            self.assertLess(float(np.max(np.abs(cvv - 0.12))), 1e-3, f"{rd} violated constant invariant")

    def test_all_extra_denoisers_and_gr2r_ext_execute_cleanly(self):
        from rabasar_extra_denoisers import EXTRA_DENOISER_NAMES
        rng = np.random.default_rng(77)
        st_vv = [rng.gamma(4.4, 0.10 / 4.4, size=(48, 48)).astype(np.float32) for _ in range(3)]
        st_vh = [rng.gamma(4.4, 0.03 / 4.4, size=(48, 48)).astype(np.float32) for _ in range(3)]
        const_st = [np.full((48, 48), 0.15, dtype=np.float32) for _ in range(3)]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for rd in sorted(EXTRA_DENOISER_NAMES) + ["gr2r_ext", "hybrid_ftv_nlm", "hybrid_gr2r_tv"]:
            ovv, ovh = rv.apply_rabasar_variant(
                st_vv[0], st_vh[0],
                temporal_stack_vv=st_vv, temporal_stack_vh=st_vh,
                temporal_target_index=0, super_mode="loo", blend_super=0.0,
                ratio_denoiser=rd, target_device=dev,
                denoiser_kwargs={"mc_samples": 2, "use_ratio_looks": True} if rd == "gr2r_ext" else None,
            )
            self.assertEqual(ovv.shape, (48, 48), f"{rd} shape mismatch")
            self.assertTrue(np.all(np.isfinite(ovv)) and np.all(ovv > 0), f"{rd} invalid VV")
            self.assertTrue(np.all(np.isfinite(ovh)) and np.all(ovh > 0), f"{rd} invalid VH")

            cvv, _ = rv.apply_rabasar_variant(
                const_st[0], const_st[0],
                temporal_stack_vv=const_st, temporal_stack_vh=const_st,
                temporal_target_index=0, super_mode="am", blend_super=0.0,
                ratio_denoiser=rd, target_device=dev,
            )
            self.assertLess(float(np.max(np.abs(cvv - 0.15))), 1e-3, f"{rd} broke constant invariant")


if __name__ == "__main__":
    unittest.main()
