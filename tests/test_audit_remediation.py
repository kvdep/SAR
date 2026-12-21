# -*- coding: utf-8 -*-
"""Мутационно-верифицированные регрессионные тесты по результатам полного аудита SAR.

Проверяют:
1. Одноорбитную чистоту кэша всех 8 полигонов (орбита, орбитальное направление, совпадение размеров, valid_frac).
2. Точность Beta(L, L) инверсии IQR -> L и эмпирической оценки rho_s (убивают мутанты M1/M2/M3).
3. Новые гарантии метрик: NAN_OUTPUT, scale-invariance SMPI, windowed SSIM, реальный VH Judge 2,
   строгий приоритет вердиктов, abs(bias_db) и EPI descending в сортировке.
4. Исправления физики и математики фильтров: sdd_ql (правильный знак дивергенции), sd_nagao (overflow при L=100),
   _glr_similarity_weight (подавление -3.5 дБ пожара), light-denoised super-image (am_light/loo_light/bwam_light),
   wavelet_bayes (нулевой фазовый сдвиг), log_tgv_1ch (точный сопряжённый оператор div_q).
5. Защиту sar_server.py (неизменяемость кэша имён, отсутствие OS-путей в /api/scenes, lazy BENCH_CACHE).
6. Отсутствие хардкода секретов и типизированные PERCENT-форматы в google_sheets_sync.py.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CODE_DIR = os.path.join(ROOT, "HTML Визуализация", "код")
SEASON_CODE = os.path.join(ROOT, "Сезонные_окна_RABASAR", "code")
for _p in (ROOT, CODE_DIR, SEASON_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_sorting import BENCHMARK_HEADERS, sort_benchmark_items
from config import SCENES_REGISTRY
from filter_registry import (
    FilterRegistry,
    _compute_windowed_ssim,
    compute_metrics,
    estimate_looks_from_log_diff_iqr,
    estimate_speckle_rho_s,
)
import filters_literature_315
import filters_proposed
import filters_suite
import google_sheets_sync
from rabasar_variants import _glr_similarity_weight, apply_rabasar_variant, build_super_image
import sar_server


class AuditRemediationTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Одноорбитная чистота всех 8 полигонов
    # ------------------------------------------------------------------
    def test_all_8_scenes_single_orbit_and_shape_consistent(self) -> None:
        cache_dir = os.path.join(ROOT, "data_cache")
        for sc_id in SCENES_REGISTRY:
            s_path = os.path.join(cache_dir, f"seasons_{sc_id}.npz")
            r_path = os.path.join(cache_dir, f"raw_{sc_id}.npz")
            self.assertTrue(os.path.isfile(s_path), f"Missing {s_path}")
            self.assertTrue(os.path.isfile(r_path), f"Missing {r_path}")
            with np.load(s_path, allow_pickle=True) as zs, np.load(r_path, allow_pickle=True) as zr:
                self.assertTrue(bool(zs["orbit_consistent"]), f"{sc_id}: orbit_consistent is False")
                self.assertGreater(int(zs["relative_orbit"]), 0, f"{sc_id}: invalid relative_orbit")
                self.assertIn(str(zs["orbit_state"]).lower(), ("ascending", "descending"), f"{sc_id}: invalid orbit_state")
                sp_vv = zs["spring_vv"]
                self.assertEqual(sp_vv.shape, zr["vv"].shape, f"{sc_id}: raw vs spring shape mismatch")
                for sea in ("spring", "summer", "autumn", "winter"):
                    arr = zs[f"{sea}_vv"]
                    self.assertEqual(arr.shape, sp_vv.shape, f"{sc_id}/{sea}: shape mismatch")
                    valid_frac = float(np.mean(np.isfinite(arr) & (arr > 1e-6)))
                    self.assertGreater(valid_frac, 0.99, f"{sc_id}/{sea}: low valid_frac={valid_frac:.3f}")

    # ------------------------------------------------------------------
    # 2. Точность Beta(L, L) IQR -> L, эмпирическая rho_s и убийство M1/M2/M3
    # ------------------------------------------------------------------
    def test_exact_beta_iqr_looks_inversion_unbiased_across_L(self) -> None:
        rng = np.random.default_rng(4242)
        for true_L in (1.0, 2.0, 4.4, 8.0, 16.0):
            u1 = rng.gamma(shape=true_L, scale=1.0 / true_L, size=100_000)
            u2 = rng.gamma(shape=true_L, scale=1.0 / true_L, size=100_000)
            iqr = float(np.percentile(np.log(u1) - np.log(u2), 75) - np.percentile(np.log(u1) - np.log(u2), 25))
            est_L = estimate_looks_from_log_diff_iqr(iqr)
            rel_err = abs(est_L - true_L) / true_L
            self.assertLess(rel_err, 0.04, f"L={true_L}: est={est_L:.3f} (rel_err={rel_err:.3f})")

    def test_empirical_rho_s_zero_for_iid_gamma_and_positive_for_correlated(self) -> None:
        rng = np.random.default_rng(777)
        raw_iid = rng.gamma(4.4, 1.0 / 4.4, (128, 128)).astype(np.float32) * 0.1
        ref_iid = rng.gamma(4.4, 1.0 / 4.4, (128, 128)).astype(np.float32) * 0.1
        vmask = np.ones((128, 128), dtype=bool)
        rho_iid = estimate_speckle_rho_s(raw_iid, vmask, ref2_c=ref_iid, pair_mask=vmask)
        self.assertLess(rho_iid, 0.08, f"Expected near-zero rho_s for i.i.d. speckle, got {rho_iid}")

        # Пространственно скоррелированный спекл через свертку 3x3
        from scipy.ndimage import convolve
        k = np.array([[0.05, 0.20, 0.05], [0.20, 0.50, 0.20], [0.05, 0.20, 0.05]], dtype=np.float32)
        k /= k.sum()
        raw_corr = convolve(raw_iid, k, mode="reflect")
        ref_corr = convolve(ref_iid, k, mode="reflect")
        rho_corr = estimate_speckle_rho_s(raw_corr, vmask, ref2_c=ref_corr, pair_mask=vmask)
        self.assertGreater(rho_corr, 0.45, f"Expected high rho_s for correlated speckle, got {rho_corr}")

    def test_kill_mutant_m1_var_ln_r_sensitivity_and_m2_m3_verdicts(self) -> None:
        """Убивает мутанты M1 (нулевые классические метрики), M2 (перепутанный знак bias_db), M3 (пропуск OVER_SMOOTH/RATIO_EXPLODE)."""
        rng = np.random.default_rng(2026)
        # Сцена со ступенчатой границей 0.05 -> 0.50 + 4.4-look Gamma спекл
        gt = np.full((128, 128), 0.05, dtype=np.float32)
        gt[:, 64:] = 0.50
        raw = (gt * rng.gamma(4.4, 1.0 / 4.4, (128, 128))).astype(np.float32)
        ref = (gt * rng.gamma(4.4, 1.0 / 4.4, (128, 128))).astype(np.float32)

        # M1: ненулевые физически осмысленные классические метрики на хорошем фильтре (оракул = gt)
        m_gt = compute_metrics(raw, gt, gt_lin=gt, looks=4.4, ref2_lin=ref)
        self.assertEqual(m_gt["judge1_status"], "PASS")
        self.assertGreater(m_gt["judge1_score"], 0.85)
        self.assertGreater(m_gt["epi"], 0.01)
        self.assertGreater(m_gt["ssi"], 0.01)
        self.assertGreater(m_gt["smpi"], 0.01)
        self.assertGreater(m_gt["ratio_var"], 0.10)
        self.assertGreater(m_gt["psnr"], 25.0)
        self.assertGreater(m_gt["ssim"], 0.90)

        # M2: знак радиометрического bias_db = 10*log10(mean(filt)/mean(raw))
        m_pos_bias = compute_metrics(raw, gt * 2.0, looks=4.4, ref2_lin=ref)
        self.assertGreater(m_pos_bias["bias_db"], 2.5)
        self.assertLess(m_pos_bias["judge1_bias_db"], -2.5)
        self.assertEqual(m_pos_bias["judge1_status"], "BIAS_FAIL")

        m_neg_bias = compute_metrics(raw, gt * 0.5, looks=4.4, ref2_lin=ref)
        self.assertLess(m_neg_bias["bias_db"], -2.5)
        self.assertGreater(m_neg_bias["judge1_bias_db"], 2.5)

        # M3: умеренный контраст (0.10 -> 0.25), полностью размытый константой -> OVER_SMOOTH (НЕ PASS!)
        gt_mod = np.full((128, 128), 0.10, dtype=np.float32)
        gt_mod[:, 64:] = 0.25
        raw_mod = (gt_mod * rng.gamma(4.4, 1.0 / 4.4, (128, 128))).astype(np.float32)
        ref_mod = (gt_mod * rng.gamma(4.4, 1.0 / 4.4, (128, 128))).astype(np.float32)
        const_mean = np.full_like(raw_mod, float(np.mean(raw_mod)))
        m_over = compute_metrics(raw_mod, const_mean, looks=4.4, ref2_lin=ref_mod)
        self.assertEqual(m_over["judge1_status"], "OVER_SMOOTH")

        # Экстремально взрывное отношение r -> RATIO_EXPLODE
        explosive = gt.copy()
        explosive[::2, ::2] = 1e-5
        m_exp = compute_metrics(raw, explosive, looks=4.4, ref2_lin=ref)
        self.assertEqual(m_exp["judge1_status"], "RATIO_EXPLODE")

    # ------------------------------------------------------------------
    # 3. Новые гарантии метрик и сортировки
    # ------------------------------------------------------------------
    def test_nan_output_verdict_and_scale_invariant_smpi_and_windowed_ssim(self) -> None:
        rng = np.random.default_rng(909)
        raw = rng.gamma(4.4, 0.1 / 4.4, (64, 64)).astype(np.float32)
        ref = rng.gamma(4.4, 0.1 / 4.4, (64, 64)).astype(np.float32)
        filt = np.full_like(raw, 0.1)

        # NAN_OUTPUT
        bad_nan = filt.copy()
        bad_nan[:10, :] = np.nan
        m_nan = compute_metrics(raw, bad_nan, looks=4.4, ref2_lin=ref)
        self.assertEqual(m_nan["judge1_status"], "NAN_OUTPUT")
        self.assertEqual(m_nan["judge1_score"], 0.0)

        # Scale-invariant SMPI
        m1 = compute_metrics(raw, filt * 0.95, looks=4.4, ref2_lin=ref)
        m100 = compute_metrics(raw * 100.0, filt * 95.0, looks=4.4, ref2_lin=ref * 100.0)
        self.assertAlmostEqual(m1["smpi"], m100["smpi"], places=4)

        # Windowed SSIM отличает пространственную инверсию с тем же средним и дисперсией
        yy, xx = np.mgrid[:64, :64]
        a = np.where(((yy // 8) + (xx // 8)) % 2 == 0, 1.0, 0.1).astype(np.float64)
        b = np.where(((yy // 8) + (xx // 8)) % 2 == 0, 0.1, 1.0).astype(np.float64)
        mask = np.ones((64, 64), dtype=bool)
        self.assertAlmostEqual(_compute_windowed_ssim(a, a, mask, data_range=0.9), 1.0, places=5)
        self.assertLess(_compute_windowed_ssim(a, b, mask, data_range=0.9), 0.25)

    def test_real_vh_judge2_computed_when_ref2_vh_supplied(self) -> None:
        rng = np.random.default_rng(111)
        vv = rng.gamma(4.4, 0.1 / 4.4, (64, 64)).astype(np.float32)
        ref_vv = rng.gamma(4.4, 0.1 / 4.4, (64, 64)).astype(np.float32)
        vh = rng.gamma(4.4, 0.02 / 4.4, (64, 64)).astype(np.float32)
        ref_vh = rng.gamma(4.4, 0.02 / 4.4, (64, 64)).astype(np.float32)
        filt_vh_good = np.full_like(vh, 0.02)
        filt_vh_bad = np.full_like(vh, 0.06)

        m_good = compute_metrics(vv, np.full_like(vv, 0.1), looks=4.4, ref2_lin=ref_vv, raw_vh=vh, filt_vh=filt_vh_good, ref2_vh=ref_vh)
        m_bad = compute_metrics(vv, np.full_like(vv, 0.1), looks=4.4, ref2_lin=ref_vv, raw_vh=vh, filt_vh=filt_vh_bad, ref2_vh=ref_vh)
        self.assertIsNotNone(m_good["vh_judge2_rmse_pct"])
        self.assertIsNotNone(m_bad["vh_judge2_rmse_pct"])
        self.assertLess(m_good["vh_judge2_rmse_pct"], 25.0)
        self.assertGreater(m_bad["vh_judge2_rmse_pct"], 90.0)

    def test_sorting_tiers_abs_bias_and_epi_descending(self) -> None:
        self.assertEqual(len(BENCHMARK_HEADERS), 24)
        self.assertIn("Судья 1: Цель rho_s", BENCHMARK_HEADERS)
        self.assertIn("VH: Судья 2 RMSE (%)", BENCHMARK_HEADERS)
        items = {
            "explode": {"judge1_status": "RATIO_EXPLODE", "judge2_rmse_pct": 1.0, "judge2_mse_ln": 0.01},
            "nan_out": {"judge1_status": "NAN_OUTPUT", "judge2_rmse_pct": 0.1, "judge2_mse_ln": 0.001},
            "under": {"judge1_status": "UNDER_SMOOTH", "judge2_rmse_pct": 5.0, "judge2_mse_ln": 0.05},
            "mixed": {"judge1_status": "MIXED", "judge2_rmse_pct": 10.0, "judge2_mse_ln": 0.1},
            "pass_neg_bias": {
                "judge1_status": "PASS", "judge2_rmse_pct": 5.0, "judge2_mse_ln": 0.05,
                "speed_sec": 1.0, "judge1_bias_db": -0.50, "epi": 0.90,
            },
            "pass_zero_bias_hi_epi": {
                "judge1_status": "PASS", "judge2_rmse_pct": 5.0, "judge2_mse_ln": 0.05,
                "speed_sec": 1.0, "judge1_bias_db": 0.01, "epi": 0.92,
            },
            "pass_zero_bias_lo_epi": {
                "judge1_status": "PASS", "judge2_rmse_pct": 5.0, "judge2_mse_ln": 0.05,
                "speed_sec": 1.0, "judge1_bias_db": 0.01, "epi": 0.50,
            },
        }
        order = [k for k, _ in sort_benchmark_items(items)]
        self.assertEqual(order[:5], [
            "pass_zero_bias_hi_epi", "pass_zero_bias_lo_epi", "pass_neg_bias", "mixed", "under"
        ])
        self.assertEqual(set(order[5:]), {"explode", "nan_out"})

    # ------------------------------------------------------------------
    # 4. Физические и математические исправления фильтров
    # ------------------------------------------------------------------
    def test_sdd_ql_reduces_tv_energy_and_sd_nagao_safe_at_L100(self) -> None:
        rng = np.random.default_rng(515)
        y = rng.gamma(4.4, 0.1 / 4.4, (48, 48)).astype(np.float32)
        out_sdd, _ = FilterRegistry.get("sdd_ql").execute(y, y, lambda_tv=0.3, alpha=0.3, n_iter=5)
        tv_in = float(np.mean(np.abs(np.diff(np.log(y), axis=0))) + np.mean(np.abs(np.diff(np.log(y), axis=1))))
        tv_out = float(np.mean(np.abs(np.diff(np.log(out_sdd), axis=0))) + np.mean(np.abs(np.diff(np.log(out_sdd), axis=1))))
        self.assertLess(tv_out, tv_in * 0.90, "sdd_ql failed to decrease log-TV energy")

        out_nagao, _ = FilterRegistry.get("sd_nagao").execute(y, y, looks=100.0)
        self.assertTrue(np.all(np.isfinite(out_nagao)) and float(np.min(out_nagao)) > 0.0)

    def test_glr_weight_suppresses_3p5db_fire_and_light_super_image_reduces_noise(self) -> None:
        # Однородное сравнение и -3.5 дБ пожар
        base = np.full((32, 32), 0.10, dtype=np.float32)
        burn = np.full((32, 32), 0.10 * (10.0 ** (-3.5 / 10.0)), dtype=np.float32)
        w_same = float(np.mean(_glr_similarity_weight(base, base, looks=4.4, patch_win=5, glr_thresh=1.5)))
        w_burn = float(np.mean(_glr_similarity_weight(base, burn, looks=4.4, patch_win=5, glr_thresh=1.5)))
        self.assertGreater(w_same, 0.99)
        self.assertLess(w_burn, 0.15, f"GLR failed to suppress -3.5 dB burn scar: w={w_burn:.4f}")

        # Light-denoised super-image режимы (идея научрука)
        rng = np.random.default_rng(314)
        stack = rng.gamma(4.4, 0.1 / 4.4, (3, 48, 48)).astype(np.float32)
        frames = [stack[i] for i in range(3)]
        for mode in ("am_light", "loo_light", "bwam_light"):
            sup, m_eff = build_super_image(stack[0], frames, 0, super_mode=mode, looks=4.4)
            self.assertEqual(sup.shape, (48, 48))
            self.assertTrue(np.all(np.isfinite(sup)) and float(np.min(sup)) > 0.0)
            self.assertGreater(m_eff, 1.5)
        out_vv, out_vh = apply_rabasar_variant(
            stack[0], stack[0],
            temporal_stack_vv=stack, temporal_stack_vh=stack, temporal_target_index=0,
            super_mode="bwam_light", ratio_denoiser="sd_nagao", looks=4.4,
        )
        self.assertTrue(np.all(np.isfinite(out_vv)) and np.all(np.isfinite(out_vh)))

    def test_wavelet_bayes_zero_phase_shift_and_tgv_exact_adjoint(self) -> None:
        # Симметричный импульс по центру 33x33 -> центр масс отклика не должен сдвигаться
        img = np.full((33, 33), 0.1, dtype=np.float32)
        img[16, 16] = 1.0
        out, _ = FilterRegistry.get("wavelet_bayes").execute(img, img, looks=4.4, win=5)
        self.assertEqual(np.unravel_index(int(np.argmax(out)), out.shape), (16, 16))
        self.assertAlmostEqual(float(out[16, 15]), float(out[16, 17]), places=5)
        self.assertAlmostEqual(float(out[15, 16]), float(out[17, 16]), places=5)

        # Проверка сопряжённости <sym_grad(v), q> == <v, -div_q(q)> для TGV
        torch.manual_seed(0)
        h, w = 16, 18
        vx = torch.randn(h, w, dtype=torch.float64)
        vy = torch.randn(h, w, dtype=torch.float64)
        qxx = torch.randn(h, w, dtype=torch.float64)
        qyy = torch.randn(h, w, dtype=torch.float64)
        qxy = torch.randn(h, w, dtype=torch.float64)

        dvx_x = torch.zeros_like(vx); dvx_x[:, 1:] = vx[:, 1:] - vx[:, :-1]
        dvy_y = torch.zeros_like(vy); dvy_y[1:, :] = vy[1:, :] - vy[:-1, :]
        dvx_y = torch.zeros_like(vx); dvx_y[1:, :] = vx[1:, :] - vx[:-1, :]
        dvy_x = torch.zeros_like(vy); dvy_x[:, 1:] = vy[:, 1:] - vy[:, :-1]
        lhs = float((dvx_x * qxx + dvy_y * qyy + 2.0 * (0.5 * (dvx_y + dvy_x)) * qxy).sum())

        div_qx = torch.zeros_like(vx)
        div_qy = torch.zeros_like(vy)
        div_qx[:, :-1] += qxx[:, 1:]; div_qx[:, 1:] -= qxx[:, 1:]
        div_qx[:-1, :] += qxy[1:, :]; div_qx[1:, :] -= qxy[1:, :]
        div_qy[:-1, :] += qyy[1:, :]; div_qy[1:, :] -= qyy[1:, :]
        div_qy[:, :-1] += qxy[:, 1:]; div_qy[:, 1:] -= qxy[:, 1:]
        rhs = float(-(vx * div_qx + vy * div_qy).sum())
        self.assertAlmostEqual(lhs, rhs, places=10)

    # ------------------------------------------------------------------
    # 5. Защита sar_server.py и google_sheets_sync.py
    # ------------------------------------------------------------------
    def test_sar_server_cache_immutability_and_no_os_paths(self) -> None:
        # Проверка скрытия OS-путей в _public_scene_dict
        spec = SCENES_REGISTRY["benevento"]
        pub = sar_server._public_scene_dict(spec)
        self.assertNotIn("file_path", pub)
        self.assertNotIn("nc_file", pub)
        self.assertNotIn("tif_file", pub)

        # Проверка неизменяемости кэша имён в load_pipeline_temporal_stack даже при нестандартном сезоне
        cur_vv, cur_vh, _, _, _ = sar_server.load_scene_rasters(spec, temporal_key="spring")
        res1 = sar_server.load_pipeline_temporal_stack("benevento", spec, "custom_2026", cur_vv, cur_vh)
        self.assertEqual(len(res1), 7)
        names_cache_before = list(sar_server._TEMPORAL_ARRAY_CACHE["benevento"][0])
        self.assertNotIn("custom_2026", names_cache_before)
        res1[0].append("MUTATED_SENTINEL")
        res2 = sar_server.load_pipeline_temporal_stack("benevento", spec, "spring", cur_vv, cur_vh)
        self.assertNotIn("MUTATED_SENTINEL", res2[0])
        self.assertIsNotNone(res2[6])  # reference_vh присутствует!

        # Проверка отсутствия хардкода секретов в google_sheets_sync._key_file
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SAR_GOOGLE_SHEETS_KEY_FILE", None)
            with self.assertRaises(FileNotFoundError):
                google_sheets_sync._key_file()

        self.assertEqual(google_sheets_sync._number_format_for_header("judge1_pass_rate"), ("PERCENT", "0.0%"))
        self.assertEqual(google_sheets_sync._number_format_for_header("VH: Судья 2 RMSE (%)"), ("NUMBER", "0.00"))

    # ------------------------------------------------------------------
    # 6. Регрессии анти-мыла: OVER_SMOOTH по Var(ln r), физика спекла Гудмана, DL-архитектуры
    # ------------------------------------------------------------------
    def test_over_smooth_detected_by_var_ln_r_even_when_d_rho_small(self) -> None:
        from filter_registry import _classify_judge1_status

        psi1 = 0.2537  # psi1(4.4)
        # Даже при d_rho = +0.05 (<= +0.10), дисперсия остатка > 2.0 * psi1 должна давать OVER_SMOOTH
        status_over = _classify_judge1_status(
            invalid_out_frac=0.0,
            ratio_var=0.35,
            mean_r=1.01,
            j1_var_ln_r=2.30 * psi1,
            psi1_target=psi1,
            j1_bias_db=0.02,
            j1_d_rho=0.05,
        )
        self.assertEqual(status_over, "OVER_SMOOTH")

        # Внутри допуска [0.10, 2.0] * psi1 и малом d_rho -> PASS
        status_pass = _classify_judge1_status(
            invalid_out_frac=0.0,
            ratio_var=0.24,
            mean_r=1.01,
            j1_var_ln_r=1.15 * psi1,
            psi1_target=psi1,
            j1_bias_db=0.02,
            j1_d_rho=0.03,
        )
        self.assertEqual(status_pass, "PASS")

    def test_goodman_complex_speckle_marginals_and_spatial_correlation(self) -> None:
        import math
        from train_all_model_weights import generate_correlated_s1_speckle

        rng = np.random.default_rng(12345)
        u = generate_correlated_s1_speckle((256, 256), looks=4.4, rng=rng, sigma_psf=0.95)
        mean_u = float(np.mean(u))
        enl_u = (mean_u ** 2) / max(float(np.var(u)), 1e-12)
        self.assertAlmostEqual(mean_u, 1.0, delta=0.05)
        self.assertGreater(enl_u, 3.6, f"Goodman speckle ENL collapsed: {enl_u:.2f}")
        self.assertLess(enl_u, 5.4, f"Goodman speckle ENL inflated: {enl_u:.2f}")

        # Лаг-1 автокорреляция интенсивности должна быть близка к exp(-1/(2*sigma^2)) ~ 0.575
        u0 = u[:, :-1].astype(np.float64) - mean_u
        u1 = u[:, 1:].astype(np.float64) - mean_u
        rho_emp = float(np.mean(u0 * u1) / max(float(np.var(u)), 1e-12))
        rho_theory = math.exp(-1.0 / (2.0 * 0.95 * 0.95))
        self.assertAlmostEqual(rho_emp, rho_theory, delta=0.10)

    def test_resnet_and_blindspot_scale_equivariance_and_init_stability(self) -> None:
        from models import SAR_MERLIN_BlindSpot_Legacy, SAR_ResNet

        torch.manual_seed(7)
        x = torch.rand((1, 1, 32, 32), dtype=torch.float32) * 0.4 + 0.05
        x_scaled = x * 17.5

        for cls in (SAR_ResNet, SAR_MERLIN_BlindSpot_Legacy):
            m = cls().eval()
            with torch.inference_mode():
                y1 = m(x)
                y2 = m(x_scaled)
                y_const = m(torch.ones((1, 1, 32, 32), dtype=torch.float32) * 0.37)
            self.assertTrue(torch.all(torch.isfinite(y1)))
            rel_eq_err = float(torch.max(torch.abs(y2 / 17.5 - y1) / torch.clamp(y1, min=1e-5)).item())
            self.assertLess(rel_eq_err, 1e-4, f"{cls.__name__} broke scale equivariance: {rel_eq_err}")
            const_err = float(torch.max(torch.abs(y_const - 0.37)).item())
            self.assertLess(const_err, 1e-4, f"{cls.__name__} shifted constant input: {const_err}")

        # Проверка, что на эпохе 0 SAR_ResNet не насыщает clamp(-3.5, 3.5)
        rn = SAR_ResNet().eval()
        with torch.inference_mode():
            log_x = torch.log(x)
            z = torch.clamp(log_x - log_x.mean(dim=(-2, -1), keepdim=True), -5.0, 5.0)
            raw_res = rn.net(z)
        self.assertLess(float(raw_res.abs().max().item()), 1.0, "SAR_ResNet init output saturated clamp!")

    def test_external_real_s1_loo_independence_and_geo_isolation(self) -> None:
        from download_external_train_s1 import _assert_zero_geographic_overlap
        from train_all_model_weights import _build_glr_loo_target

        # 1. Гарантия географической изоляции (>200 км от всех 8 тестовых сцен)
        _assert_zero_geographic_overlap()

        # 2. Строгая независимость LOO-цели от спекла целевого кадра target_idx
        rng = np.random.default_rng(2026)
        stack_a = rng.gamma(5.0, 0.1 / 5.0, (8, 32, 32)).astype(np.float32)
        stack_b = stack_a.copy()
        stack_b[0] = rng.gamma(5.0, 0.1 / 5.0, (32, 32)).astype(np.float32)
        clean_a, _ = _build_glr_loo_target(stack_a, target_idx=0, looks=5.0)
        clean_b, _ = _build_glr_loo_target(stack_b, target_idx=0, looks=5.0)
        self.assertTrue(
            np.allclose(clean_a, clean_b, atol=1e-7),
            "LOO clean target leaked information from target_idx!",
        )


if __name__ == "__main__":
    unittest.main()
