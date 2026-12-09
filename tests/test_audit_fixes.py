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

from config import SCENES_REGISTRY
import filter_registry
from filter_registry import (
    FilterRegistry,
    aggregate_judge1_summary,
    build_valid_sar_mask,
    compute_judge1_score,
    compute_metrics,
)
import filters_literature_315
import filters_proposed
import filters_suite
import models
import train_all_model_weights


class AuditRegressionTests(unittest.TestCase):
    def test_nodata_masking_ignores_1e6_fill(self):
        rng = np.random.default_rng(101)
        shape = (64, 64)
        # Синтетический однородный 4.4-look speckle + 40% nodata-заливки 1e-6 сверху
        raw = rng.gamma(shape=4.4, scale=0.05 / 4.4, size=shape).astype(np.float32)
        ref2 = rng.gamma(shape=4.4, scale=0.05 / 4.4, size=shape).astype(np.float32)
        filt = np.full(shape, 0.05, dtype=np.float32)

        raw[:26, :] = 1e-6
        ref2[:26, :] = 1e-6
        filt[:26, :] = 1e-6

        mask = build_valid_sar_mask(raw, filt, ref2)
        self.assertEqual(int(mask[:26, :].sum()), 0)
        self.assertGreater(int(mask[26:, :].sum()), 0)

        metrics = compute_metrics(raw, filt, looks=4.4, ref2_lin=ref2)
        self.assertAlmostEqual(metrics["valid_frac"], 38.0 / 64.0, delta=0.02)
        # Если 1e-6 не маскировать, looks_est падает ниже 1.5 и MSE_ln взрывается
        self.assertGreater(metrics["looks_est"], 3.0)
        self.assertLess(metrics["judge2_mse_ln"], 0.65)

    def test_continuous_judge1_score_and_mixed_tie_aggregation(self):
        ideal = compute_judge1_score(
            j1_bias_db=0.0, j1_var_ln_r=0.2564, psi1_target=0.2564, j1_d_rho=0.0, ratio_var=1.0, mean_r=1.0,
        )
        mid = compute_judge1_score(
            j1_bias_db=0.15, j1_var_ln_r=0.20, psi1_target=0.2564, j1_d_rho=0.08, ratio_var=1.2, mean_r=1.02,
        )
        bad = compute_judge1_score(
            j1_bias_db=1.2, j1_var_ln_r=0.02, psi1_target=0.2564, j1_d_rho=0.35, ratio_var=25.0, mean_r=2.1,
        )
        self.assertAlmostEqual(ideal, 1.0, places=5)
        self.assertGreater(ideal, mid)
        self.assertGreater(mid, bad)
        self.assertGreaterEqual(bad, 0.0)

        agg = aggregate_judge1_summary(
            ["PASS", "PASS", "OVER_SMOOTH", "OVER_SMOOTH"],
            scores=[0.90, 0.85, 0.40, 0.45],
        )
        self.assertEqual(agg["judge1_status"], "MIXED")
        self.assertEqual(agg["judge1_pass_count"], 2)
        self.assertAlmostEqual(agg["judge1_pass_rate"], 0.5, places=6)
        self.assertAlmostEqual(agg["judge1_score"], 0.65, places=6)

    def test_single_date_judge2_depends_on_filtered_output(self):
        rng = np.random.default_rng(102)
        raw = rng.gamma(shape=4.4, scale=0.05 / 4.4, size=(64, 64)).astype(np.float32)
        out_smooth, _ = FilterRegistry.get("boxcar").execute(raw, raw, win=7)

        m_raw = compute_metrics(raw, raw, looks=4.4, ref2_lin=None)
        m_smooth = compute_metrics(raw, out_smooth, looks=4.4, ref2_lin=None)
        self.assertNotAlmostEqual(m_raw["judge2_mse_ln"], m_smooth["judge2_mse_ln"], places=4)
        self.assertLess(m_smooth["judge2_mse_ln"], m_raw["judge2_mse_ln"])

    def test_vh_cross_pol_metrics_detect_vh_corruption(self):
        rng = np.random.default_rng(103)
        vv = rng.gamma(shape=4.4, scale=0.08 / 4.4, size=(48, 48)).astype(np.float32)
        vh = rng.gamma(shape=4.4, scale=0.01 / 4.4, size=(48, 48)).astype(np.float32)
        ref2_vv = rng.gamma(shape=4.4, scale=0.08 / 4.4, size=(48, 48)).astype(np.float32)
        ref2_vh = rng.gamma(shape=4.4, scale=0.01 / 4.4, size=(48, 48)).astype(np.float32)

        m_clean = compute_metrics(vv, vv, looks=4.4, ref2_lin=ref2_vv, raw_vh=vh, filt_vh=vh, ref2_vh=ref2_vh)
        m_corrupt = compute_metrics(vv, vv, looks=4.4, ref2_lin=ref2_vv, raw_vh=vh, filt_vh=vv * 5.0, ref2_vh=ref2_vh)
        self.assertLess(abs(m_clean["vh_bias_db"]), 0.05)
        self.assertGreater(m_clean["vh_judge1_score"], m_corrupt["vh_judge1_score"])
        self.assertGreater(abs(m_corrupt["vh_bias_db"]), 10.0)

    def test_tau_v_respects_target_index_and_skips_nodata_frames(self):
        rng = np.random.default_rng(104)
        frames = [
            rng.gamma(shape=4.4, scale=0.05 / 4.4, size=(32, 32)).astype(np.float32)
            for _ in range(4)
        ]
        stack = np.stack(frames, axis=0)
        vv = frames[1]
        # При большом пороге delta_thresh_db=50.0 TAU-V пропускает все валидные даты и обязан
        # совпадать с Quegan-Yu (без двойного учёта кадра index=1).
        out_tv, _ = FilterRegistry.get("tau_v").execute(
            vv, vv, temporal_stack_vv=stack, temporal_stack_vh=stack,
            temporal_target_index=1, temporal_positions=[0, 1, 2, 3],
            win=5, delta_thresh_db=50.0,
        )
        out_qy, _ = FilterRegistry.get("quegan_yu").execute(
            vv, vv, temporal_stack_vv=stack, temporal_stack_vh=stack,
            temporal_target_index=1, temporal_positions=[0, 1, 2, 3], win=5, temporal_count=0,
        )
        rel_diff = float(np.max(np.abs(out_tv - out_qy)) / np.mean(out_qy))
        self.assertLess(rel_diff, 1e-5)

        # Кадр с nodata-заливкой 1e-6 не должен занижать среднюю яркость целевой даты
        stack_nodata = stack.copy()
        stack_nodata[3, :, :] = 1e-6
        out_masked, _ = FilterRegistry.get("tau_v").execute(
            vv, vv, temporal_stack_vv=stack_nodata, temporal_stack_vh=stack_nodata,
            temporal_target_index=1, temporal_positions=[0, 1, 2, 3], win=5,
        )
        mean_ratio = float(np.mean(out_masked) / np.mean(vv))
        self.assertAlmostEqual(mean_ratio, 1.0, delta=0.05)

    def test_j_inv_lee_strict_blindspot_invariance(self):
        rng = np.random.default_rng(105)
        vv = rng.gamma(shape=4.4, scale=0.05 / 4.4, size=(48, 48)).astype(np.float32)
        vh = vv * 0.25
        vv_pert = vv.copy()
        vv_pert[24, 24] = np.float32(vv[24, 24] * 10.0)

        spec = FilterRegistry.get("j_inv_lee")
        out_base, _ = spec.execute(vv, vh, win=7, looks=4.4)
        out_pert, _ = spec.execute(vv_pert, vh, win=7, looks=4.4)
        self.assertAlmostEqual(float(out_base[24, 24]), float(out_pert[24, 24]), places=6)

    def test_joint_ftv_no_vv_to_vh_leakage_and_no_wrap(self):
        vv = np.full((48, 48), 0.02, dtype=np.float32)
        vv[:, 24:] = 0.80
        vh = np.full((48, 48), 0.05, dtype=np.float32)
        out_vv, out_vh = FilterRegistry.get("joint_ftv").execute(vv, vh, alpha=0.08, K=5)
        self.assertLess(float(np.max(np.abs(out_vh - 0.05))), 1e-4)
        self.assertLess(float(np.mean(out_vv[:, 0])), 0.05)

    def test_mulog_tv_and_dpad_increase_enl(self):
        rng = np.random.default_rng(106)
        vv = rng.gamma(shape=4.4, scale=0.05 / 4.4, size=(64, 64)).astype(np.float32)
        raw_enl = compute_metrics(vv, vv, looks=4.4)["enl"]
        for fid, kw in (("mulog_tv", {"looks": 4.4, "lambda_tv": 0.4, "n_admm": 4}), ("dpad", {"n_iter": 15, "dt": 0.15})):
            out_vv, _ = FilterRegistry.get(fid).execute(vv, vv, **kw)
            self.assertGreater(compute_metrics(vv, out_vv, looks=4.4)["enl"], raw_enl * 1.15, msg=fid)

    def test_deterministic_filters_const_scale_and_boundary_invariants(self):
        rng = np.random.default_rng(107)
        const = np.full((32, 32), 0.25, dtype=np.float32)
        tex = rng.gamma(shape=4.4, scale=0.04 / 4.4, size=(32, 32)).astype(np.float32)
        tex[:, 16:] *= 8.0
        # Контрастная граница верх/низ для выявления циклической свёртки / np.roll wrap
        edge = np.full((32, 32), 0.01, dtype=np.float32)
        edge[16:, :] = 1.0

        filters_to_check = (
            ("bilateral", {"d": 5, "sigma_color": 0.25, "sigma_space": 3.0}),
            ("joint_ftv", {"alpha": 0.05, "K": 4}),
            ("rpca_ialm", {"lam_mult": 1.0, "max_iter": 15}),
            ("tau_p", {"radius": 2, "h_param": 1.5}),
            ("guided_nlm", {"looks": 4.4, "radius": 2, "h_param": 1.8}),
            ("ppb_gamma", {"looks": 4.4, "radius": 2, "patch_rad": 1, "h_param": 2.0}),
            ("wavelet_bayes", {"looks": 4.4, "win": 5}),
            ("sdd_ql", {"lambda_tv": 0.15, "alpha": 0.2, "n_iter": 3}),
            ("dpad", {"n_iter": 8, "dt": 0.15}),
            ("dir_kuan", {"win": 7, "looks": 4.4}),
            ("mulog_tv", {"looks": 4.4, "lambda_tv": 0.3, "n_admm": 4}),
            ("aitv_sar", {"lambda_tv": 0.25, "alpha_ai": 0.3, "n_admm": 5, "looks": 4.4}),
            ("cf_nls_yj", {"looks": 4.4, "n_iter": 1, "patch_size": 5, "radius": 3, "k_sim": 6}),
        )
        scale = 25.0
        for fid, kw in filters_to_check:
            spec = FilterRegistry.get(fid)
            out_c, _ = spec.execute(const, const, **kw)
            const_err = float(np.max(np.abs(out_c - 0.25)) / 0.25)
            self.assertLess(const_err, 5e-3, msg=f"{fid} ConstErr={const_err}")

            out_1, _ = spec.execute(tex, tex, **kw)
            out_s, _ = spec.execute(tex * scale, tex * scale, **kw)
            scale_err = float(np.mean(np.abs(out_s / scale - out_1)) / (np.mean(out_1) + 1e-8))
            self.assertLess(scale_err, 2e-2, msg=f"{fid} ScaleErr={scale_err}")

            out_e, _ = spec.execute(edge, edge, **kw)
            self.assertLess(float(np.mean(out_e[0, :])), 0.05, msg=f"{fid} top border wrap leak")
            self.assertGreater(float(np.mean(out_e[-1, :])), 0.70, msg=f"{fid} bottom border wrap leak")

    def test_dl_models_zero_var_gate_and_resunet_dec_res1_grad(self):
        # Все 14 DL-классов принимают положительную линейную интенсивность y > 0
        # и обязаны точно сохранять положительную константу с ConstErr == 0.
        const_y = torch.full((2, 1, 32, 32), 0.25, dtype=torch.float32)
        rng_y = torch.rand((1, 1, 32, 32), dtype=torch.float32) + 0.1
        all_dl_classes = (
            models.SAR_ResNet, models.SAR_MERLIN_CNN, models.MERLIN_AttnUNet_CBAM,
            models.MERLIN_ResUNet_Deep, models.MERLIN_DenseDilated_CNN, models.MERLIN_UNet_Base,
            models.SAR_MERLIN_BlindSpot_Legacy, models.MERLIN_Scale_Study, models.SAR_ResNet_Study,
            models.SAR_Restormer, models.SAR_Restormer_V2, models.SAR_YOLO26,
            models.SAR_NAFNet, models.SAR_RPN_ConvNeXt,
        )
        for cls in all_dl_classes:
            net = cls().eval()
            with torch.no_grad():
                out_c = net(const_y)
            self.assertLess(float((out_c - const_y).abs().max()), 1e-5, msg=cls.__name__)

        # Проверка масштабной эквивариантности через _run_dl_tiled (без усечения p99.5)
        tex_np = (np.random.default_rng(109).gamma(shape=4.4, scale=0.05 / 4.4, size=(32, 32))).astype(np.float32)
        resunet = models.MERLIN_ResUNet_Deep().eval()
        out_1 = filters_suite._run_dl_tiled(resunet, tex_np, patch_size=32, overlap=0)
        out_25 = filters_suite._run_dl_tiled(resunet, tex_np * 25.0, patch_size=32, overlap=0)
        rel_scale_err = float(np.max(np.abs(out_25 / 25.0 - out_1)) / (np.mean(out_1) + 1e-8))
        self.assertLess(rel_scale_err, 1e-4)

        # Проверяем, что dec_res1 больше не dead-module и участвует в обратном распространении
        resunet_train = models.MERLIN_ResUNet_Deep().train()
        out = resunet_train(rng_y)
        out.pow(2).mean().backward()
        grad_norm = sum(p.grad.detach().abs().sum().item() for p in resunet_train.dec_res1.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_correlated_s1_speckle_and_disjoint_folds(self):
        rng = np.random.default_rng(108)
        sp = train_all_model_weights.generate_correlated_s1_speckle((256, 256), looks=4.4, rng=rng)
        enl = float(np.mean(sp) ** 2 / np.var(sp))
        self.assertGreater(enl, 3.2)
        self.assertLess(enl, 5.8)

        a = set(train_all_model_weights.FOLD_A_TRAIN)
        b = set(train_all_model_weights.FOLD_B_TRAIN)
        self.assertTrue(a.isdisjoint(b))
        self.assertEqual(a | b, set(SCENES_REGISTRY.keys()))


if __name__ == "__main__":
    unittest.main()
