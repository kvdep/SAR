# -*- coding: utf-8 -*-
"""Глубокая многофакторная абляция метода 42 (RABASAR) по всем осям пространства:
1. Суперизображение: am, loo, bwam_glr, bwam_joint, median
2. Пространственное сглаживание суперизображения: blend_super in {0.0, 0.25, 0.5}
3. Денойзер отношения:
   - rpn_old_disk (старые веса на диске, in-sample)
   - rpn_clean_all_insample (новые веса, all_scenes — для измерения утечки)
   - rpn_clean_cv_oos (строгая 2-fold CV без утечки!)
   - rpn_clean_synth (синтетика без утечки)
   - ratio_rpn_v2_synth (новая краесохраняющая ratio-сеть, синтетика, без утечки)
   - ratio_rpn_v2_cv_oos (новая краесохраняющая ratio-сеть, 2-fold CV, без утечки)
   - sd_nagao (win=5/7, alpha=0.10/0.20/0.35, hellinger/kl)
   - tau_p (h=1.4/1.8/2.2)
   - bilateral
   - rulog_admm (точный Zhao 2019 z-Fisher ADMM)
4. Полная оценка на:
   - всех 8 реальных сценах (Судья 1 VV+VH, Судья 2, ENL, EPI, Bias, d_rho, Moran's I, Top-5% EdgeGradRet, FlatNoiseRem, Edge/Flat, время),
   - синтетическом тесте резкости границ (STATIC и DYNAMIC step-edge 10-90% width, 2px line, point target),
   - симуляции свежего пожара/гари на реальном лесу `forest` (VV/VH спад, VH_CNR, контраст границы).
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
PROJECT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))
for p in (PROJECT_DIR, CODE_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import SCENES_REGISTRY, WEIGHTS_DIR, load_scene_rasters
from filter_registry import aggregate_judge1_summary, compute_metrics
import filters_suite
import filters_literature_315 as flit
import rabasar_variants as rv
from temporal_holdout import split_temporal_holdout
from train_all_model_weights import ALL_SCENES, FOLD_A_TRAIN, FOLD_B_TRAIN, generate_correlated_s1_speckle
from train_rabasar_dl_ablation import LOGS_DIR, StructuredLogger, select_device


WEIGHTS_AB_DIR = os.path.join(WEIGHTS_DIR, "rabasar_ablation")
ABLATION_ROOT = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")


def sobel_mag_db(arr: np.ndarray) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(arr.astype(np.float64), 1e-6))
    return np.hypot(ndimage.sobel(db, axis=1), ndimage.sobel(db, axis=0))


def measure_step_width_10_90(profile: np.ndarray) -> Tuple[float, float]:
    lo = float(np.mean(profile[:20]))
    hi = float(np.mean(profile[-20:]))
    amp = hi - lo
    if abs(amp) < 1e-6:
        return 40.0, 0.0
    norm = (profile - lo) / amp
    c = len(profile) // 2
    seg = norm[c - 20 : c + 21]
    i10 = np.where(seg >= 0.1)[0]
    i90 = np.where(seg >= 0.9)[0]
    if len(i10) == 0 or len(i90) == 0:
        w = 40.0
    else:
        def _pos(th: float) -> float:
            idx = int(np.where(seg >= th)[0][0])
            if idx == 0:
                return 0.0
            v0, v1 = seg[idx - 1], seg[idx]
            return (idx - 1) + (th - v0) / max(v1 - v0, 1e-9)
        w = max(0.0, _pos(0.9) - _pos(0.1))
    slope = float(np.max(np.abs(np.diff(profile[c - 10 : c + 11]))))
    return w, slope


def build_ablation_grid() -> List[Dict[str, Any]]:
    """Формирует сбалансированную 28-конфигурационную сетку по всем осям RABASAR."""
    old_w = os.path.join(WEIGHTS_DIR, "sar_rpn_trigamma.pth")
    w_all = os.path.join(WEIGHTS_AB_DIR, "rpn_clean_all_insample.pth")
    w_syn = os.path.join(WEIGHTS_AB_DIR, "rpn_clean_synth.pth")
    w_v2_syn = os.path.join(WEIGHTS_AB_DIR, "ratio_rpn_v2_synth.pth")

    grid: List[Dict[str, Any]] = [
        # --- Группа A: Базовая линия и проверка утечки DL (in-sample vs OOS CV vs synth) ---
        {"id": "A01_base_rpn_old_b025", "group": "A_dl_leakage", "leakage_free": False, "super_mode": "am", "blend_super": 0.25, "ratio_denoiser": "rpn_trigamma", "weights_mode": "fixed", "weights_path": old_w},
        {"id": "A02_base_rpn_old_b000", "group": "A_dl_leakage", "leakage_free": False, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "rpn_trigamma", "weights_mode": "fixed", "weights_path": old_w},
        {"id": "A03_rpn_clean_all_insample", "group": "A_dl_leakage", "leakage_free": False, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "rpn_trigamma", "weights_mode": "fixed", "weights_path": w_all},
        {"id": "A04_rpn_clean_cv_oos", "group": "A_dl_leakage", "leakage_free": True, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "rpn_trigamma", "weights_mode": "cv_rpn"},
        {"id": "A05_rpn_clean_synth_oos", "group": "A_dl_leakage", "leakage_free": True, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "rpn_trigamma", "weights_mode": "fixed", "weights_path": w_syn},
        {"id": "A06_rpn_clean_cv_loo", "group": "A_dl_leakage", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "rpn_trigamma", "weights_mode": "cv_rpn"},

        # --- Группа B: Новая краесохраняющая DL сеть SAR_Ratio_RPN_ConvNeXt (zero-leakage) ---
        {"id": "B01_ratio_rpn_v2_synth_am_b000", "group": "B_new_dl", "leakage_free": True, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "ratio_rpn_v2", "weights_mode": "fixed", "weights_path": w_v2_syn},
        {"id": "B02_ratio_rpn_v2_synth_loo_b000", "group": "B_new_dl", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "ratio_rpn_v2", "weights_mode": "fixed", "weights_path": w_v2_syn},
        {"id": "B03_ratio_rpn_v2_synth_bwam_b000", "group": "B_new_dl", "leakage_free": True, "super_mode": "bwam_joint", "blend_super": 0.00, "ratio_denoiser": "ratio_rpn_v2", "weights_mode": "fixed", "weights_path": w_v2_syn, "glr_thresh": 1.5},
        {"id": "B04_ratio_rpn_v2_cv_am_b000", "group": "B_new_dl", "leakage_free": True, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "ratio_rpn_v2", "weights_mode": "cv_v2"},
        {"id": "B05_ratio_rpn_v2_cv_loo_b000", "group": "B_new_dl", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "ratio_rpn_v2", "weights_mode": "cv_v2"},
        {"id": "B06_ratio_rpn_v2_cv_bwam_b000", "group": "B_new_dl", "leakage_free": True, "super_mode": "bwam_joint", "blend_super": 0.00, "ratio_denoiser": "ratio_rpn_v2", "weights_mode": "cv_v2", "glr_thresh": 1.5},

        # --- Группа C: Ось суперизображения (am vs loo vs bwam_glr vs bwam_joint vs median) при SD-Nagao ---
        {"id": "C01_am_sdnagao_b000", "group": "C_super_mode", "leakage_free": True, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 5},
        {"id": "C02_loo_sdnagao_b000", "group": "C_super_mode", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 5},
        {"id": "C03_bwam_glr15_sdnagao_b000", "group": "C_super_mode", "leakage_free": True, "super_mode": "bwam_glr", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "glr_thresh": 1.5, "sd_alpha": 0.20, "sd_win": 5},
        {"id": "C04_bwam_glr08_sdnagao_b000", "group": "C_super_mode", "leakage_free": True, "super_mode": "bwam_glr", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "glr_thresh": 0.8, "sd_alpha": 0.20, "sd_win": 5},
        {"id": "C05_bwam_joint15_sdnagao_b000", "group": "C_super_mode", "leakage_free": True, "super_mode": "bwam_joint", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "glr_thresh": 1.5, "sd_alpha": 0.20, "sd_win": 5},
        {"id": "C06_median_sdnagao_b000", "group": "C_super_mode", "leakage_free": True, "super_mode": "median", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 5},

        # --- Группа D: Ось blend_super и параметров SD-Nagao (резкость границ vs ENL) ---
        {"id": "D01_loo_sdnagao_b025", "group": "D_blend_sd", "leakage_free": True, "super_mode": "loo", "blend_super": 0.25, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 5},
        {"id": "D02_loo_sdnagao_b050", "group": "D_blend_sd", "leakage_free": True, "super_mode": "loo", "blend_super": 0.50, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 5},
        {"id": "D03_loo_sdnagao_w7_a20", "group": "D_blend_sd", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 7},
        {"id": "D04_loo_sdnagao_w5_a05", "group": "D_blend_sd", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "sd_alpha": 0.05, "sd_win": 5},
        {"id": "D05_bwam_joint_sdnagao_w7", "group": "D_blend_sd", "leakage_free": True, "super_mode": "bwam_joint", "blend_super": 0.00, "ratio_denoiser": "sd_nagao", "glr_thresh": 1.5, "sd_alpha": 0.20, "sd_win": 7},

        # --- Группа E: Альтернативные классические и вариационные денойзеры отношения (TAU-P, Bilateral, RuLoG-ADMM) ---
        {"id": "E01_loo_taup_h18_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "tau_p", "tau_p_h": 1.8},
        {"id": "E02_bwam_joint_taup_h18_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "bwam_joint", "blend_super": 0.00, "ratio_denoiser": "tau_p", "glr_thresh": 1.5, "tau_p_h": 1.8},
        {"id": "E03_loo_taup_h14_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "tau_p", "tau_p_h": 1.4},
        {"id": "E04_loo_bilateral_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "bilateral", "bilateral_sc": 0.35},
        {"id": "E05_am_rulog_admm_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "am", "blend_super": 0.00, "ratio_denoiser": "rulog_admm", "rulog_admm_iter": 6, "rulog_sigma_mult": 1.0},
        {"id": "E06_loo_rulog_admm_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "loo", "blend_super": 0.00, "ratio_denoiser": "rulog_admm", "rulog_admm_iter": 6, "rulog_sigma_mult": 1.0},
        {"id": "E07_bwam_joint_rulog_admm_b000", "group": "E_ratio_den", "leakage_free": True, "super_mode": "bwam_joint", "blend_super": 0.00, "ratio_denoiser": "rulog_admm", "glr_thresh": 1.5, "rulog_admm_iter": 6, "rulog_sigma_mult": 1.0},
    ]
    return grid


def resolve_weights_for_scene(cfg: Dict[str, Any], scene_id: str) -> Optional[str]:
    """Для CV-конфигураций гарантирует строгий OOS: на сценах FOLD_A применяются веса fold_b, и наоборот."""
    wmode = cfg.get("weights_mode")
    if wmode == "fixed":
        return cfg.get("weights_path")
    if wmode == "cv_rpn":
        if scene_id in FOLD_A_TRAIN:
            return os.path.join(WEIGHTS_AB_DIR, "rpn_clean_fold_b.pth")
        assert scene_id in FOLD_B_TRAIN
        return os.path.join(WEIGHTS_AB_DIR, "rpn_clean_fold_a.pth")
    if wmode == "cv_v2":
        if scene_id in FOLD_A_TRAIN:
            return os.path.join(WEIGHTS_AB_DIR, "ratio_rpn_v2_fold_b.pth")
        assert scene_id in FOLD_B_TRAIN
        return os.path.join(WEIGHTS_AB_DIR, "ratio_rpn_v2_fold_a.pth")
    return None


def exec_cfg(cfg: Dict[str, Any], vv: np.ndarray, vh: np.ndarray, st_vv, st_vh, t_idx: int, t_pos, scene_id: str, dev: torch.device):
    wpath = resolve_weights_for_scene(cfg, scene_id)
    kw = {
        "temporal_stack_vv": st_vv,
        "temporal_stack_vh": st_vh,
        "temporal_target_index": t_idx,
        "temporal_positions": t_pos,
        "temporal_count": 0,
        "super_mode": cfg["super_mode"],
        "blend_super": cfg["blend_super"],
        "ratio_denoiser": cfg["ratio_denoiser"],
        "weights_path": wpath,
        "target_device": dev,
    }
    for opt_k in ("glr_thresh", "glr_win", "sd_alpha", "sd_win", "sd_dist", "tau_p_h", "tau_p_radius", "bilateral_sc", "rulog_admm_iter", "rulog_sigma_mult"):
        if opt_k in cfg:
            kw[opt_k] = cfg[opt_k]
    return rv.apply_rabasar_variant(vv, vh, **kw)


def main() -> None:
    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ABLATION_ROOT, f"rabasar_deep_run_{run_id}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, f"rabasar_deep_ablation_{run_id}.log")
    logger = StructuredLogger(log_path, {"ABL": os.path.abspath(__file__), "VAR": os.path.join(CODE_DIR, "rabasar_variants.py")})
    logger.log("ABL", f"START RABASAR deep ablation | device={dev} | out_dir={out_dir}")

    grid = build_ablation_grid()
    logger.log("ABL", f"Total grid configurations: {len(grid)} x {len(ALL_SCENES)} scenes = {len(grid) * len(ALL_SCENES)} runs")

    # 1. Предзагрузка всех 8 сцен + масок топ-5% сильных границ
    scene_cache: Dict[str, Dict[str, Any]] = {}
    for sc_id in ALL_SCENES:
        sc = SCENES_REGISTRY[sc_id]
        vv, vh, _, _, _ = load_scene_rasters(sc, "spring")
        H, W = vv.shape
        sd = np.load(sc.seasons_file)
        avail = [s for s in ("winter", "spring", "summer", "autumn") if f"{s}_vv" in sd and f"{s}_vh" in sd]
        in_s, ref_s = split_temporal_holdout(avail, "spring")
        s_idx = {n: i for i, n in enumerate(avail)}
        st_vv, st_vh = [], []
        for s in in_s:
            av, ah = sd[f"{s}_vv"].astype(np.float32), sd[f"{s}_vh"].astype(np.float32)
            if av.shape != (H, W):
                av = np.array(Image.fromarray(av).resize((W, H), Image.Resampling.BILINEAR))
                ah = np.array(Image.fromarray(ah).resize((W, H), Image.Resampling.BILINEAR))
            st_vv.append(av)
            st_vh.append(ah)
        ref2_vv = sd[f"{ref_s}_vv"].astype(np.float32)
        ref2_vh = sd[f"{ref_s}_vh"].astype(np.float32)
        if ref2_vv.shape != (H, W):
            ref2_vv = np.array(Image.fromarray(ref2_vv).resize((W, H), Image.Resampling.BILINEAR))
            ref2_vh = np.array(Image.fromarray(ref2_vh).resize((W, H), Image.Resampling.BILINEAR))

        # Маска сильных границ (топ-5% градиента сырого суперизображения) и гладких зон (<50%)
        sup0, _ = rv.build_super_image(vv, st_vv, in_s.index("spring"), super_mode="am")
        valid = vv > 1e-5
        g_sup = sobel_mag_db(sup0)
        edge_mask = valid & (g_sup >= float(np.percentile(g_sup[valid], 95)))
        flat_mask = valid & (g_sup <= float(np.percentile(g_sup[valid], 50)))
        g_raw = sobel_mag_db(vv)
        ref_edge = float(np.mean(g_raw[edge_mask]))
        ref_flat = float(np.mean(g_raw[flat_mask]))

        scene_cache[sc_id] = {
            "vv": vv, "vh": vh, "st_vv": st_vv, "st_vh": st_vh,
            "t_idx": in_s.index("spring"), "t_pos": [s_idx[s] for s in in_s],
            "ref2_vv": ref2_vv, "ref2_vh": ref2_vh,
            "edge_mask": edge_mask, "flat_mask": flat_mask,
            "ref_edge": ref_edge, "ref_flat": ref_flat,
        }

    # 2. Подготовка синтетического теста резкости границ (STATIC + DYNAMIC) и теста гари на forest
    rng_syn = np.random.default_rng(2026)
    P = 256
    clean_st = np.full((P, P), 0.05, dtype=np.float32)
    clean_st[:, 128:] = 0.20
    clean_st[63:65, 20:100] = 0.50
    clean_st[192, 64] = 5.0
    clean_bg = np.full((P, P), 0.05, dtype=np.float32)
    syn_draws = [[generate_correlated_s1_speckle((P, P), looks=4.4, rng=rng_syn) for _ in range(3)] for _ in range(4)]

    # Гарь на реальном forest
    fc = scene_cache["forest"]
    H_f, W_f = fc["vv"].shape
    cy, cx, rs = H_f // 2, W_f // 2, 32
    scar = np.zeros((H_f, W_f), dtype=bool)
    scar[cy - rs : cy + rs, cx - rs : cx + rs] = True
    ring = np.zeros((H_f, W_f), dtype=bool)
    ring[cy - rs - 24 : cy + rs + 24, cx - rs - 24 : cx + rs + 24] = True
    ring &= ~scar
    in_e = scar.copy()
    in_e[cy - rs + 3 : cy + rs - 3, cx - rs + 3 : cx + rs - 3] = False
    out_e = np.zeros((H_f, W_f), dtype=bool)
    out_e[cy - rs - 3 : cy + rs + 3, cx - rs - 3 : cx + rs + 3] = True
    out_e &= ~scar

    vv_fire = fc["vv"].copy()
    vh_fire = fc["vh"].copy()
    vv_fire[scar] *= 10.0 ** (-2.0 / 10.0)
    vh_fire[scar] *= 10.0 ** (-3.0 / 10.0)
    st_fire_vv = [a.copy() for a in fc["st_vv"]]
    st_fire_vh = [a.copy() for a in fc["st_vh"]]
    st_fire_vv[fc["t_idx"]] = vv_fire
    st_fire_vh[fc["t_idx"]] = vh_fire

    detail_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    edge_fire_rows: List[Dict[str, Any]] = []

    for ci, cfg in enumerate(grid, 1):
        cid = cfg["id"]
        sc_metrics = []
        for sc_id in ALL_SCENES:
            sc_d = scene_cache[sc_id]
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ovv, ovh = exec_cfg(cfg, sc_d["vv"], sc_d["vh"], sc_d["st_vv"], sc_d["st_vh"], sc_d["t_idx"], sc_d["t_pos"], sc_id, dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            m = compute_metrics(
                sc_d["vv"], ovv, gt_lin=None, looks=4.4, ref2_lin=sc_d["ref2_vv"],
                raw_vh=sc_d["vh"], filt_vh=ovh, ref2_vh=sc_d["ref2_vh"],
            )
            g = sobel_mag_db(ovv)
            e_ret = float(np.mean(g[sc_d["edge_mask"]])) / sc_d["ref_edge"]
            f_rem = float(np.mean(g[sc_d["flat_mask"]])) / sc_d["ref_flat"]
            sharp_r = e_ret / max(f_rem, 1e-6)

            row = {
                "config_id": cid, "group": cfg["group"], "leakage_free": cfg["leakage_free"],
                "super_mode": cfg["super_mode"], "blend_super": cfg["blend_super"], "ratio_denoiser": cfg["ratio_denoiser"],
                "scene_id": sc_id, "judge1_status": m["judge1_status"], "judge1_score": round(m["judge1_score"], 4),
                "vh_judge1_status": m.get("vh_judge1_status", ""), "vh_judge1_score": round(float(m.get("vh_judge1_score") or 0), 4),
                "vh_bias_db": round(float(m.get("vh_bias_db") or 0), 4),
                "judge2_rmse_pct": round(m["judge2_rmse_pct"], 2), "judge2_mse_ln": round(m["judge2_mse_ln"], 4),
                "judge1_bias_db": round(m["judge1_bias_db"], 4), "judge1_var_ln_r": round(m["judge1_var_ln_r"], 4),
                "judge1_d_rho": round(m["judge1_d_rho"], 4), "enl": round(m["enl"], 2), "epi": round(m["epi"], 4),
                "moran_i": round(m["moran_i"], 4), "edge_grad_ret": round(e_ret, 4),
                "flat_noise_rem": round(f_rem, 4), "edge_flat_ratio": round(sharp_r, 3), "elapsed_sec": round(dt, 4),
            }
            detail_rows.append(row)
            sc_metrics.append(row)

        # Синтетические тесты резкости границ (STATIC + DYNAMIC)
        st_prof, dy_prof = np.zeros(P), np.zeros(P)
        st_l2, dy_l2, st_pt, dy_pt = [], [], [], []
        for sp in syn_draws:
            w0 = clean_st * sp[0]
            s_stat = [w0, clean_st * sp[1], clean_st * sp[2]]
            s_dyn = [w0, clean_bg * sp[1], clean_bg * sp[2]]
            o_st, _ = exec_cfg(cfg, w0, w0, s_stat, s_stat, 0, [0, 1, 2], "forest", dev)
            o_dy, _ = exec_cfg(cfg, w0, w0, s_dyn, s_dyn, 0, [0, 1, 2], "forest", dev)
            db_st = 10.0 * np.log10(np.maximum(o_st, 1e-6))
            db_dy = 10.0 * np.log10(np.maximum(o_dy, 1e-6))
            st_prof += np.mean(db_st[100:180, :], axis=0) / len(syn_draws)
            dy_prof += np.mean(db_dy[100:180, :], axis=0) / len(syn_draws)
            st_l2.append(float(np.mean(db_st[63:65, 30:90]) - np.mean(db_st[45:55, 30:90])))
            dy_l2.append(float(np.mean(db_dy[63:65, 30:90]) - np.mean(db_dy[45:55, 30:90])))
            st_pt.append(float(db_st[192, 64] - np.mean(db_st[180:188, 50:80])))
            dy_pt.append(float(db_dy[192, 64] - np.mean(db_dy[180:188, 50:80])))
        w_st, sl_st = measure_step_width_10_90(st_prof)
        w_dy, sl_dy = measure_step_width_10_90(dy_prof)

        # Тест пожара/гари на forest
        f_ovv, f_ovh = exec_cfg(cfg, vv_fire, vh_fire, st_fire_vv, st_fire_vh, fc["t_idx"], fc["t_pos"], "forest", dev)
        f_dvv = 10.0 * math.log10(float(np.mean(f_ovv[scar])) / float(np.mean(fc["vv"][scar])))
        f_dvh = 10.0 * math.log10(float(np.mean(f_ovh[scar])) / float(np.mean(fc["vh"][scar])))
        ls = np.log(np.maximum(f_ovh[scar], 1e-8))
        lr = np.log(np.maximum(f_ovh[ring], 1e-8))
        f_cnr = abs(float(np.mean(ls) - np.mean(lr))) / math.sqrt(0.5 * (float(np.var(ls)) + float(np.var(lr))) + 1e-12)
        f_edge = 10.0 * math.log10(float(np.mean(f_ovh[in_e])) / float(np.mean(f_ovh[out_e])))

        j1_agg = aggregate_judge1_summary([r["judge1_status"] for r in sc_metrics], scores=[r["judge1_score"] for r in sc_metrics])
        vh_agg = aggregate_judge1_summary([r["vh_judge1_status"] for r in sc_metrics], scores=[r["vh_judge1_score"] for r in sc_metrics])

        def _m(k: str) -> float:
            return float(np.mean([r[k] for r in sc_metrics]))

        srow = {
            "config_id": cid, "group": cfg["group"], "leakage_free": cfg["leakage_free"],
            "super_mode": cfg["super_mode"], "blend_super": cfg["blend_super"], "ratio_denoiser": cfg["ratio_denoiser"],
            "judge1_status": j1_agg["judge1_status"], "judge1_pass_count": j1_agg["judge1_pass_count"],
            "judge1_score": round(j1_agg["judge1_score"], 4), "vh_judge1_score": round(vh_agg["judge1_score"], 4),
            "judge2_rmse_pct": round(_m("judge2_rmse_pct"), 2), "judge2_mse_ln": round(_m("judge2_mse_ln"), 4),
            "bias_vv_db": round(_m("judge1_bias_db"), 4), "bias_vh_db": round(_m("vh_bias_db"), 4),
            "var_ln_r": round(_m("judge1_var_ln_r"), 4), "d_rho": round(_m("judge1_d_rho"), 4),
            "enl": round(_m("enl"), 2), "epi": round(_m("epi"), 4), "moran_i": round(_m("moran_i"), 4),
            "edge_grad_ret": round(_m("edge_grad_ret"), 4), "flat_noise_rem": round(_m("flat_noise_rem"), 4),
            "edge_flat_ratio": round(_m("edge_flat_ratio"), 3),
            "static_width_px": round(w_st, 2), "dynamic_width_px": round(w_dy, 2),
            "dynamic_line2px_db": round(float(np.mean(dy_l2)), 2),
            "fire_vh_drop_db": round(f_dvh, 2), "fire_vh_cnr": round(f_cnr, 3), "fire_edge_db": round(f_edge, 2),
            "speed_sec": round(_m("elapsed_sec"), 4),
        }
        summary_rows.append(srow)
        edge_fire_rows.append({
            "config_id": cid, "group": cfg["group"], "super_mode": cfg["super_mode"],
            "blend_super": cfg["blend_super"], "ratio_denoiser": cfg["ratio_denoiser"],
            "static_width_px": round(w_st, 2), "static_slope_db_px": round(sl_st, 2),
            "static_line2px_db": round(float(np.mean(st_l2)), 2), "static_pt_db": round(float(np.mean(st_pt)), 2),
            "dynamic_width_px": round(w_dy, 2), "dynamic_slope_db_px": round(sl_dy, 2),
            "dynamic_line2px_db": round(float(np.mean(dy_l2)), 2), "dynamic_pt_db": round(float(np.mean(dy_pt)), 2),
            "real_edge_grad_ret": round(_m("edge_grad_ret"), 4), "real_flat_noise_rem": round(_m("flat_noise_rem"), 4),
            "real_edge_flat_ratio": round(_m("edge_flat_ratio"), 3),
            "fire_vv_drop_db": round(f_dvv, 2), "fire_vh_drop_db": round(f_dvh, 2),
            "fire_vh_cnr": round(f_cnr, 3), "fire_edge_db": round(f_edge, 2),
        })
        logger.log(
            "ABL",
            f"[{ci:2d}/{len(grid)}] {cid:32s} | J1={srow['judge1_status']:11s}({srow['judge1_pass_count']}/8, sc={srow['judge1_score']:.3f}) "
            f"| J2={srow['judge2_rmse_pct']:5.2f}% | ENL={srow['enl']:5.2f} | EPI={srow['epi']:.3f} | "
            f"W_st={w_st:.2f} W_dy={w_dy:.2f} | FireCNR={f_cnr:.3f} Edge={f_edge:+.2f}dB | {srow['speed_sec']:.3f}s",
        )

    # Сортируем сводку по комбинированному балансу: J1 PASS/score, затем J2 RMSE
    summary_sorted = sorted(summary_rows, key=lambda r: (-r["judge1_score"], r["judge2_rmse_pct"]))

    def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(os.path.join(out_dir, "rabasar_deep_summary.csv"), summary_sorted)
    _write_csv(os.path.join(out_dir, "rabasar_deep_detail.csv"), detail_rows)
    _write_csv(os.path.join(out_dir, "rabasar_edge_and_fire_audit.csv"), edge_fire_rows)

    leakage_rows = [r for r in summary_rows if r["group"] in ("A_dl_leakage", "B_new_dl")]
    _write_csv(os.path.join(out_dir, "rabasar_dl_leakage_comparison.csv"), leakage_rows)

    manifest = {
        "run_id": run_id,
        "status": "complete",
        "device": str(dev),
        "output_dir": os.path.relpath(out_dir, PROJECT_DIR),
        "configs": len(grid),
        "scenes": list(ALL_SCENES),
        "log_file": os.path.relpath(log_path, PROJECT_DIR),
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(os.path.join(ABLATION_ROOT, "latest_rabasar_deep_run.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    logger.log("ABL", f"COMPLETE! Saved summary/detail/edge/leakage CSVs to {out_dir}")


if __name__ == "__main__":
    main()
