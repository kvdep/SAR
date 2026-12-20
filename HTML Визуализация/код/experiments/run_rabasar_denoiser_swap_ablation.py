# -*- coding: utf-8 -*-
"""Систематическая абляция сменного денойзера отношения D(tau_t) в схеме RABASAR.

Проверяет гипотезу: является ли `rpn_trigamma` оптимальным денойзером отношения в RABASAR,
или другие семейства фильтров (классические SAR, нелокальные, вариационные/PDE,
другие DL-модели репозитория, новые откалиброванные лог-денойзеры) превосходят его
по Судье 1, Судье 2, ENL, EPI, резкости статических и динамических границ и сохранению пожаров/гарей.

Два этапа:
- Stage 1 (широкий скрининг): 31 денойзер x 2 режима суперизображения (am, loo) при blend_super=0.0 = 62 конфигурации
  на всех 8 реальных сценах + аудит границ (W_st, W_dy, city top-5% EdgeGradRet) + аудит гари (forest) + Corr(out, super_img).
- Stage 2 (глубокий тюнинг): для ТОП-8 Парето-денойзеров (разных семейств) проверяются режимы
  bwam_joint / median, коррекция смещения отношения (ratio_bias_correct) и ключевые гиперпараметры.
"""

from __future__ import annotations

import csv
import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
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
import filters_proposed
import filters_literature_315 as flit
import rabasar_variants as rv
from run_rabasar_deep_ablation import (
    ABLATION_ROOT,
    WEIGHTS_AB_DIR,
    measure_step_width_10_90,
    sobel_mag_db,
)
from temporal_holdout import split_temporal_holdout
from train_all_model_weights import ALL_SCENES, FOLD_A_TRAIN, generate_correlated_s1_speckle
from train_rabasar_dl_ablation import LOGS_DIR, StructuredLogger, select_device


def build_stage1_catalog() -> List[Dict[str, Any]]:
    """31 сменный денойзер всех семейств репозитория + новые лог-денойзеры."""
    old_w = os.path.join(WEIGHTS_DIR, "sar_rpn_trigamma.pth")
    syn_w = os.path.join(WEIGHTS_AB_DIR, "rpn_clean_synth.pth")

    return [
        # --- Эталоны RPN (для прямого сравнения с базовыми 42, 42.5, 42.1) ---
        {"tag": "rpn_old", "family": "0_rpn_ref", "denoiser": "rpn_trigamma", "weights_mode": "fixed", "weights_path": old_w, "leakage_free": False},
        {"tag": "rpn_synth_42_5", "family": "0_rpn_ref", "denoiser": "rpn_trigamma", "weights_mode": "fixed", "weights_path": syn_w, "leakage_free": True},
        {"tag": "ratio_rpn_v2_cv", "family": "0_rpn_ref", "denoiser": "ratio_rpn_v2", "weights_mode": "cv_v2", "leakage_free": True},
        # --- Другие DL-модели репозитория ---
        {"tag": "gr2r_gamma", "family": "1_dl_other", "denoiser": "gr2r_gamma", "leakage_free": True},
        {"tag": "mer_cbam", "family": "1_dl_other", "denoiser": "mer_cbam", "leakage_free": False},
        {"tag": "mer_dense", "family": "1_dl_other", "denoiser": "mer_dense", "leakage_free": False},
        {"tag": "restormer", "family": "1_dl_other", "denoiser": "restormer", "leakage_free": False},
        {"tag": "yolo26_n", "family": "1_dl_other", "denoiser": "yolo26_n", "leakage_free": False},
        # --- Классические статистические SAR (включая контрольный boxcar) ---
        {"tag": "boxcar_ctrl", "family": "2_classical", "denoiser": "boxcar", "denoiser_kwargs": {"window_size": 7}, "leakage_free": True},
        {"tag": "lee", "family": "2_classical", "denoiser": "lee", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "enhanced_lee", "family": "2_classical", "denoiser": "enhanced_lee", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "enhanced_frost", "family": "2_classical", "denoiser": "enhanced_frost", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "gamma_map", "family": "2_classical", "denoiser": "gamma_map", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "j_inv_lee", "family": "2_classical", "denoiser": "j_inv_lee", "denoiser_kwargs": {"win": 5}, "leakage_free": True},
        {"tag": "dir_kuan", "family": "2_classical", "denoiser": "dir_kuan", "denoiser_kwargs": {"win": 7}, "leakage_free": True},
        {"tag": "sd_nagao", "family": "2_classical", "denoiser": "sd_nagao", "sd_alpha": 0.20, "sd_win": 5, "leakage_free": True},
        # --- Нелокальные и патчевые ---
        {"tag": "ppb_gamma", "family": "3_nonlocal", "denoiser": "ppb_gamma", "leakage_free": True},
        {"tag": "tau_p", "family": "3_nonlocal", "denoiser": "tau_p", "tau_p_h": 1.6, "tau_p_radius": 2, "leakage_free": True},
        {"tag": "guided_nlm", "family": "3_nonlocal", "denoiser": "guided_nlm", "leakage_free": True},
        {"tag": "cf_nls_yj", "family": "3_nonlocal", "denoiser": "cf_nls_yj", "leakage_free": True},
        {"tag": "log_nlm", "family": "3_nonlocal", "denoiser": "log_nlm", "denoiser_kwargs": {"h_mult": 0.85}, "leakage_free": True},
        # --- Вариационные / PDE ---
        {"tag": "joint_ftv", "family": "4_variational", "denoiser": "joint_ftv", "leakage_free": True},
        {"tag": "mulog_tv", "family": "4_variational", "denoiser": "mulog_tv", "leakage_free": True},
        {"tag": "gli_rtde", "family": "4_variational", "denoiser": "gli_rtde", "leakage_free": True},
        {"tag": "aitv_sar", "family": "4_variational", "denoiser": "aitv_sar", "leakage_free": True},
        {"tag": "srad", "family": "4_variational", "denoiser": "srad", "leakage_free": True},
        {"tag": "dpad", "family": "4_variational", "denoiser": "dpad", "leakage_free": True},
        # --- Специальные лог- и z-Fisher ---
        {"tag": "bilateral", "family": "5_log_zfisher", "denoiser": "bilateral", "bilateral_sc": 0.35, "leakage_free": True},
        {"tag": "rulog_admm", "family": "5_log_zfisher", "denoiser": "rulog_admm", "rulog_admm_iter": 6, "rulog_sigma_mult": 1.0, "leakage_free": True},
        {"tag": "log_guided", "family": "5_log_zfisher", "denoiser": "log_guided", "denoiser_kwargs": {"radius": 4, "eps_mult": 1.0}, "leakage_free": True},
        {"tag": "log_wavelet_bayes", "family": "5_log_zfisher", "denoiser": "log_wavelet_bayes", "denoiser_kwargs": {"wavelet": "db4", "level": 3, "thresh_mult": 1.0}, "leakage_free": True},
    ]


def build_stage1_grid() -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for item in build_stage1_catalog():
        for sm in ("am", "loo"):
            cfg = dict(item)
            cfg["id"] = f"S1_{sm}_{item['tag']}"
            cfg["super_mode"] = sm
            cfg["blend_super"] = 0.0
            cfg["ratio_bias_correct"] = False
            grid.append(cfg)
    return grid


def resolve_weights_path(cfg: Dict[str, Any], sc_id: str) -> str | None:
    wm = cfg.get("weights_mode")
    if wm == "fixed":
        return cfg["weights_path"]
    if wm == "cv_v2":
        if sc_id in FOLD_A_TRAIN:
            return os.path.join(WEIGHTS_AB_DIR, "ratio_rpn_v2_fold_b.pth")
        return os.path.join(WEIGHTS_AB_DIR, "ratio_rpn_v2_fold_a.pth")
    return None


def exec_swap_cfg(
    cfg: Dict[str, Any],
    vv: np.ndarray,
    vh: np.ndarray,
    st_vv: List[np.ndarray],
    st_vh: List[np.ndarray],
    t_idx: int,
    t_pos: List[int],
    sc_id: str,
    dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    kw: Dict[str, Any] = {
        "temporal_stack_vv": st_vv,
        "temporal_stack_vh": st_vh,
        "temporal_target_index": t_idx,
        "temporal_positions": t_pos,
        "super_mode": cfg["super_mode"],
        "blend_super": float(cfg.get("blend_super", 0.0)),
        "ratio_denoiser": cfg["denoiser"],
        "weights_path": resolve_weights_path(cfg, sc_id),
        "target_device": dev,
        "ratio_bias_correct": bool(cfg.get("ratio_bias_correct", False)),
    }
    for k in ("glr_thresh", "glr_win", "sd_alpha", "sd_win", "sd_dist", "tau_p_h", "tau_p_radius", "bilateral_sc", "rulog_admm_iter", "rulog_sigma_mult", "denoiser_kwargs"):
        if k in cfg:
            kw[k] = cfg[k]
    return rv.apply_rabasar_variant(vv, vh, **kw)


def evaluate_cfg_full(
    cfg: Dict[str, Any],
    scene_cache: Dict[str, Dict[str, Any]],
    syn_pack: Dict[str, Any],
    fire_pack: Dict[str, Any],
    dev: torch.device,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    cid = cfg["id"]
    detail_rows: List[Dict[str, Any]] = []
    sc_metrics: List[Dict[str, Any]] = []
    city_corr_super = 0.0

    for sc_id in ALL_SCENES:
        sc_d = scene_cache[sc_id]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_vv, out_vh = exec_swap_cfg(
            cfg, sc_d["vv"], sc_d["vh"], sc_d["st_vv"], sc_d["st_vh"],
            sc_d["t_idx"], sc_d["t_pos"], sc_id, dev,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        m = compute_metrics(
            sc_d["vv"], out_vv, gt_lin=None, looks=4.4,
            ref2_lin=sc_d["ref2_vv"], raw_vh=sc_d["vh"], filt_vh=out_vh, ref2_vh=sc_d["ref2_vh"],
        )
        m["time_ms"] = round(elapsed_ms, 2)

        g_out = sobel_mag_db(out_vv)
        edge_ret = float(np.mean(g_out[sc_d["edge_mask"]])) / max(sc_d["ref_edge"], 1e-6)
        flat_rem = 1.0 - float(np.mean(g_out[sc_d["flat_mask"]])) / max(sc_d["ref_flat"], 1e-6)
        m["edge_grad_ret"] = round(edge_ret, 4)
        m["flat_noise_rem"] = round(flat_rem, 4)

        if sc_id == "city":
            mask = sc_d["vv"] > 1e-5
            sup_c = sc_d["sup_am"]
            city_corr_super = float(np.corrcoef(
                np.log(np.maximum(out_vv[mask], 1e-6)),
                np.log(np.maximum(sup_c[mask], 1e-6)),
            )[0, 1])

        sc_metrics.append(m)
        detail_rows.append({
            "config_id": cid,
            "family": cfg["family"],
            "denoiser": cfg["tag"],
            "super_mode": cfg["super_mode"],
            "ratio_bias_correct": cfg.get("ratio_bias_correct", False),
            "scene": sc_id,
            "judge1_status": m["judge1_status"],
            "judge1_score": round(float(m["judge1_score"]), 4),
            "judge1_score_vh": round(float(m.get("vh_judge1_score") or 0.0), 4),
            "judge2_rmse_pct": round(float(m.get("judge2_rmse_pct") or 0.0), 2),
            "judge2_rmse_pct_vh": round(float(m.get("vh_judge2_rmse_pct") or 0.0), 2),
            "bias_vv_db": round(float(m["judge1_bias_db"]), 4),
            "bias_vh_db": round(float(m.get("vh_bias_db") or 0.0), 4),
            "enl": round(float(m["enl"]), 2),
            "epi": round(float(m["epi"]), 4),
            "d_rho": round(float(m["judge1_d_rho"]), 4),
            "var_log_ratio": round(float(m["judge1_var_ln_r"]), 4),
            "moran_i": round(float(m["moran_i"]), 4),
            "edge_grad_ret": m["edge_grad_ret"],
            "flat_noise_rem": m["flat_noise_rem"],
            "time_ms": m["time_ms"],
        })

    # Синтетические границы STATIC и DYNAMIC (усреднение по 3 реализациям спекла)
    st_ws, st_sl, dy_ws, dy_sl = [], [], [], []
    clean_st = syn_pack["clean_st"]
    clean_bg = syn_pack["clean_bg"]
    for sp in syn_pack["draws"]:
        s_frames = [clean_st * sp[k] for k in range(3)]
        d_frames = [clean_bg * sp[0], clean_st * sp[1], clean_bg * sp[2]]
        ov_s, _ = exec_swap_cfg(cfg, s_frames[1], s_frames[1], s_frames, s_frames, 1, [0, 1, 2], "forest", dev)
        ov_d, _ = exec_swap_cfg(cfg, d_frames[1], d_frames[1], d_frames, d_frames, 1, [0, 1, 2], "forest", dev)
        ws, sls = measure_step_width_10_90(np.mean(10.0 * np.log10(np.maximum(ov_s[90:170, :], 1e-6)), axis=0))
        wd, sld = measure_step_width_10_90(np.mean(10.0 * np.log10(np.maximum(ov_d[90:170, :], 1e-6)), axis=0))
        st_ws.append(ws)
        st_sl.append(sls)
        dy_ws.append(wd)
        dy_sl.append(sld)

    # Симуляция гари/пожара на реальном forest (-2 дБ VV / -3 дБ VH), строго по формуле run_rabasar_deep_ablation
    ov_f, oh_f = exec_swap_cfg(
        cfg, fire_pack["vv_fire"], fire_pack["vh_fire"],
        fire_pack["st_fire_vv"], fire_pack["st_fire_vh"],
        fire_pack["t_idx"], fire_pack["t_pos"], "forest", dev,
    )
    scar, ring, in_e, out_e = fire_pack["scar"], fire_pack["ring"], fire_pack["in_e"], fire_pack["out_e"]
    fc_vv, fc_vh = scene_cache["forest"]["vv"], scene_cache["forest"]["vh"]
    fire_drop_vv = float(10.0 * np.log10(float(np.mean(ov_f[scar])) / max(float(np.mean(fc_vv[scar])), 1e-8)))
    fire_drop_vh = float(10.0 * np.log10(float(np.mean(oh_f[scar])) / max(float(np.mean(fc_vh[scar])), 1e-8)))
    ls = np.log(np.maximum(oh_f[scar], 1e-8))
    lr = np.log(np.maximum(oh_f[ring], 1e-8))
    fire_cnr_vh = abs(float(np.mean(ls) - np.mean(lr))) / float(np.sqrt(0.5 * (float(np.var(ls)) + float(np.var(lr))) + 1e-12))
    fire_edge_vh = float(10.0 * np.log10(float(np.mean(oh_f[in_e])) / max(float(np.mean(oh_f[out_e])), 1e-8)))

    j1_agg = aggregate_judge1_summary(
        [m["judge1_status"] for m in sc_metrics],
        scores=[float(m["judge1_score"]) for m in sc_metrics],
    )
    pass_cnt = sum(1 for m in sc_metrics if m["judge1_status"] == "PASS")
    city_idx = ALL_SCENES.index("city")

    summary_row = {
        "config_id": cid,
        "family": cfg["family"],
        "denoiser": cfg["tag"],
        "super_mode": cfg["super_mode"],
        "ratio_bias_correct": cfg.get("ratio_bias_correct", False),
        "leakage_free": cfg.get("leakage_free", True),
        "params_note": json.dumps(cfg.get("denoiser_kwargs", {}), ensure_ascii=False) if cfg.get("denoiser_kwargs") else "",
        "judge1_status": j1_agg["judge1_status"],
        "pass_count_8": pass_cnt,
        "judge1_score": round(float(np.mean([float(m["judge1_score"]) for m in sc_metrics])), 4),
        "judge1_score_vh": round(float(np.mean([float(m.get("vh_judge1_score") or 0.0) for m in sc_metrics])), 4),
        "judge2_rmse_pct": round(float(np.mean([float(m.get("judge2_rmse_pct") or 0.0) for m in sc_metrics])), 2),
        "judge2_rmse_pct_vh": round(float(np.mean([float(m.get("vh_judge2_rmse_pct") or 0.0) for m in sc_metrics])), 2),
        "bias_vv_db": round(float(np.mean([float(m["judge1_bias_db"]) for m in sc_metrics])), 4),
        "bias_vh_db": round(float(np.mean([float(m.get("vh_bias_db") or 0.0) for m in sc_metrics])), 4),
        "abs_bias_vh_max_db": round(float(np.max([abs(float(m.get("vh_bias_db") or 0.0)) for m in sc_metrics])), 4),
        "enl": round(float(np.mean([float(m["enl"]) for m in sc_metrics])), 2),
        "epi": round(float(np.mean([float(m["epi"]) for m in sc_metrics])), 4),
        "d_rho": round(float(np.mean([float(m["judge1_d_rho"]) for m in sc_metrics])), 4),
        "var_log_ratio": round(float(np.mean([float(m["judge1_var_ln_r"]) for m in sc_metrics])), 4),
        "moran_i": round(float(np.mean([float(m["moran_i"]) for m in sc_metrics])), 4),
        "city_edge_grad_ret": round(sc_metrics[city_idx]["edge_grad_ret"], 4),
        "city_flat_noise_rem": round(sc_metrics[city_idx]["flat_noise_rem"], 4),
        "city_corr_with_super": round(city_corr_super, 4),
        "static_width_px": round(float(np.mean(st_ws)), 3),
        "dynamic_width_px": round(float(np.mean(dy_ws)), 3),
        "dynamic_slope_db_px": round(float(np.mean(dy_sl)), 3),
        "fire_drop_vv_db": round(fire_drop_vv, 3),
        "fire_drop_vh_db": round(fire_drop_vh, 3),
        "fire_cnr_vh": round(fire_cnr_vh, 3),
        "fire_edge_vh_db": round(fire_edge_vh, 3),
        "time_ms_avg": round(float(np.mean([m["time_ms"] for m in sc_metrics])), 1),
    }
    return summary_row, detail_rows


def build_stage2_tuning_grid(stage1_rows: List[Dict[str, Any]], catalog_by_tag: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Отбирает лучшие денойзеры из Stage 1 по всем семействам и строит сетку тюнинга Stage 2."""
    # Считаем композитный балл (баланс J1, J2, ENL, FireCNR, динамическая резкость, низкий Bias VH)
    def _balanced_score(r: Dict[str, Any]) -> float:
        j1 = float(r["judge1_score"])
        j2_term = max(0.0, (80.0 - float(r["judge2_rmse_pct"])) / 20.0)
        enl_term = min(float(r["enl"]), 20.0) / 20.0
        fire_term = min(float(r["fire_cnr_vh"]), 1.5) / 1.5
        edge_term = max(0.0, (5.0 - float(r["dynamic_width_px"])) / 4.0)
        bias_pen = max(0.0, abs(float(r["bias_vh_db"])) - 0.15)
        return 0.30 * j1 + 0.25 * j2_term + 0.15 * enl_term + 0.15 * fire_term + 0.15 * edge_term - 0.30 * bias_pen

    non_rpn = [r for r in stage1_rows if r["family"] != "0_rpn_ref" and float(r["enl"]) >= 8.0 and float(r["judge2_rmse_pct"]) <= 78.0]
    selected_tags: List[str] = []

    # 1. Лучший из каждого семейства (1_dl_other, 2_classical, 3_nonlocal, 4_variational, 5_log_zfisher)
    for fam in ("1_dl_other", "2_classical", "3_nonlocal", "4_variational", "5_log_zfisher"):
        fcands = [r for r in non_rpn if r["family"] == fam and r["denoiser"] != "boxcar_ctrl"]
        if fcands:
            best_f = max(fcands, key=_balanced_score)
            if best_f["denoiser"] not in selected_tags:
                selected_tags.append(best_f["denoiser"])

    # 2. Добираем топ-3 общих лидера по J2 (при ENL >= 9 и W_dy <= 4.0) и по J1 (при ENL >= 10)
    j2_cands = [r for r in non_rpn if r["denoiser"] not in selected_tags and float(r["dynamic_width_px"]) <= 4.5]
    if j2_cands:
        selected_tags.append(min(j2_cands, key=lambda r: float(r["judge2_rmse_pct"]))["denoiser"])
    j1_cands = [r for r in non_rpn if r["denoiser"] not in selected_tags and float(r["enl"]) >= 10.0]
    if j1_cands:
        selected_tags.append(max(j1_cands, key=lambda r: float(r["judge1_score"]))["denoiser"])
    bal_cands = [r for r in non_rpn if r["denoiser"] not in selected_tags]
    if bal_cands:
        selected_tags.append(max(bal_cands, key=_balanced_score)["denoiser"])

    # Специфические гиперпараметры для прицельного тюнинга
    extra_param_variants: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {
        "enhanced_lee": [("w7", {"denoiser_kwargs": {"window_size": 7, "damping": 1.0}}), ("w7_d2", {"denoiser_kwargs": {"window_size": 7, "damping": 2.0}})],
        "enhanced_frost": [("w7", {"denoiser_kwargs": {"window_size": 7, "damping": 1.5}})],
        "gamma_map": [("w7", {"denoiser_kwargs": {"window_size": 7}})],
        "lee": [("w7", {"denoiser_kwargs": {"window_size": 7}})],
        "j_inv_lee": [("w7", {"denoiser_kwargs": {"win": 7}})],
        "ppb_gamma": [("h12", {"denoiser_kwargs": {"h_param": 1.2}}), ("h20", {"denoiser_kwargs": {"h_param": 2.0}})],
        "tau_p": [("h14", {"tau_p_h": 1.4}), ("h22", {"tau_p_h": 2.2})],
        "guided_nlm": [("h16", {"denoiser_kwargs": {"h_param": 1.6}})],
        "cf_nls_yj": [("it2", {"denoiser_kwargs": {"n_iter": 2}})],
        "log_nlm": [("h06", {"denoiser_kwargs": {"h_mult": 0.60}}), ("h11", {"denoiser_kwargs": {"h_mult": 1.15}})],
        "log_guided": [("r6_e15", {"denoiser_kwargs": {"radius": 6, "eps_mult": 1.5}}), ("r3_e07", {"denoiser_kwargs": {"radius": 3, "eps_mult": 0.7}})],
        "log_wavelet_bayes": [("tm14", {"denoiser_kwargs": {"wavelet": "db4", "level": 3, "thresh_mult": 1.4}}), ("sym4", {"denoiser_kwargs": {"wavelet": "sym4", "level": 3, "thresh_mult": 1.0}})],
        "joint_ftv": [("a08", {"denoiser_kwargs": {"alpha": 0.8, "K": 20}}), ("a20", {"denoiser_kwargs": {"alpha": 2.0, "K": 25}})],
        "mulog_tv": [("l05", {"denoiser_kwargs": {"lambda_tv": 0.5}}), ("l12", {"denoiser_kwargs": {"lambda_tv": 1.2}})],
        "aitv_sar": [("l06", {"denoiser_kwargs": {"lambda_tv": 0.6, "alpha_ai": 0.3}})],
        "gli_rtde": [("ek025", {"denoiser_kwargs": {"edge_k": 0.25}})],
        "sd_nagao": [("w7_a20", {"sd_win": 7, "sd_alpha": 0.20})],
        "rulog_admm": [("sm14", {"rulog_sigma_mult": 1.4, "rulog_admm_iter": 8})],
        "bilateral": [("sc055", {"bilateral_sc": 0.55})],
        "gr2r_gamma": [("a035", {"denoiser_kwargs": {"alpha_split": 0.35, "mc_samples": 4}})],
    }

    s2_grid: List[Dict[str, Any]] = []
    for tag in selected_tags[:8]:
        base = dict(catalog_by_tag[tag])
        # 1) BWAM-Joint (защита от сдвигов орбит и пожаров) + bias_correct=True
        c_bw = dict(base)
        c_bw["id"] = f"S2_bwamj_bc_{tag}"
        c_bw["super_mode"] = "bwam_joint"
        c_bw["glr_thresh"] = 1.5
        c_bw["blend_super"] = 0.0
        c_bw["ratio_bias_correct"] = True
        s2_grid.append(c_bw)

        # 2) LOO + bias_correct=True (устраняем систематический Bias VV/VH у классических LOO)
        c_loo = dict(base)
        c_loo["id"] = f"S2_loo_bc_{tag}"
        c_loo["super_mode"] = "loo"
        c_loo["blend_super"] = 0.0
        c_loo["ratio_bias_correct"] = True
        s2_grid.append(c_loo)

        # 3) AM + bias_correct=True + лучший тюнинг гиперпараметра (если задан)
        for ptag, p_override in extra_param_variants.get(tag, [])[:1]:
            c_t = dict(base)
            c_t.update(p_override)
            c_t["id"] = f"S2_am_bc_{tag}_{ptag}"
            c_t["super_mode"] = "am"
            c_t["blend_super"] = 0.0
            c_t["ratio_bias_correct"] = True
            s2_grid.append(c_t)

            c_tl = dict(base)
            c_tl.update(p_override)
            c_tl["id"] = f"S2_bwamj_bc_{tag}_{ptag}"
            c_tl["super_mode"] = "bwam_joint"
            c_tl["glr_thresh"] = 1.5
            c_tl["blend_super"] = 0.0
            c_tl["ratio_bias_correct"] = True
            s2_grid.append(c_tl)

    return s2_grid


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(ABLATION_ROOT, f"rabasar_swap_run_{run_id}")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, f"rabasar_swap_ablation_{run_id}.log")
    logger = StructuredLogger(log_path, {"SWAP": os.path.abspath(__file__), "VAR": os.path.join(CODE_DIR, "rabasar_variants.py")})
    logger.log("SWAP", f"START RABASAR Denoiser-Swap Ablation | device={dev} | out_dir={out_dir}")

    # 1. Предзагрузка всех 8 сцен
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

        sup_am, _ = rv.build_super_image(vv, st_vv, in_s.index("spring"), super_mode="am")
        valid = vv > 1e-5
        g_sup = sobel_mag_db(sup_am)
        edge_mask = valid & (g_sup >= float(np.percentile(g_sup[valid], 95)))
        flat_mask = valid & (g_sup <= float(np.percentile(g_sup[valid], 50)))
        g_raw = sobel_mag_db(vv)
        scene_cache[sc_id] = {
            "vv": vv, "vh": vh, "st_vv": st_vv, "st_vh": st_vh,
            "t_idx": in_s.index("spring"), "t_pos": [s_idx[s] for s in in_s],
            "ref2_vv": ref2_vv, "ref2_vh": ref2_vh, "sup_am": sup_am,
            "edge_mask": edge_mask, "flat_mask": flat_mask,
            "ref_edge": float(np.mean(g_raw[edge_mask])),
            "ref_flat": float(np.mean(g_raw[flat_mask])),
        }

    # 2. Синтетика (STATIC/DYNAMIC ступенька) и гарь на forest
    rng_syn = np.random.default_rng(2026)
    P = 256
    clean_st = np.full((P, P), 0.05, dtype=np.float32)
    clean_st[:, 128:] = 0.20
    clean_bg = np.full((P, P), 0.05, dtype=np.float32)
    syn_pack = {
        "clean_st": clean_st,
        "clean_bg": clean_bg,
        "draws": [[generate_correlated_s1_speckle((P, P), looks=4.4, rng=rng_syn) for _ in range(3)] for _ in range(3)],
    }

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
    fire_pack = {
        "vv_fire": vv_fire, "vh_fire": vh_fire,
        "st_fire_vv": st_fire_vv, "st_fire_vh": st_fire_vh,
        "t_idx": fc["t_idx"], "t_pos": fc["t_pos"],
        "scar": scar, "ring": ring, "in_e": in_e, "out_e": out_e,
    }

    # 3. Stage 1: 62 конфигурации
    s1_grid = build_stage1_grid()
    catalog_by_tag = {item["tag"]: item for item in build_stage1_catalog()}
    logger.log("SWAP", f"STAGE 1: {len(s1_grid)} configs x {len(ALL_SCENES)} scenes")

    s1_summary: List[Dict[str, Any]] = []
    s1_detail: List[Dict[str, Any]] = []
    for idx, cfg in enumerate(s1_grid, 1):
        srow, drows = evaluate_cfg_full(cfg, scene_cache, syn_pack, fire_pack, dev)
        s1_summary.append(srow)
        s1_detail.extend(drows)
        logger.log(
            "SWAP",
            f"[S1 {idx:02d}/{len(s1_grid)}] {srow['config_id']:26s} | "
            f"J1={srow['judge1_score']:.3f} ({srow['pass_count_8']}/8) | J2={srow['judge2_rmse_pct']:5.2f}% | "
            f"BiasVH={srow['bias_vh_db']:+.3f} | ENL={srow['enl']:5.2f} | EPI={srow['epi']:.3f} | "
            f"Wst/Wdy={srow['static_width_px']:.2f}/{srow['dynamic_width_px']:.2f} | "
            f"Fire={srow['fire_cnr_vh']:.2f}/{srow['fire_edge_vh_db']:+.2f}dB | {srow['time_ms_avg']:.0f}ms",
        )

    write_csv(os.path.join(out_dir, "rabasar_swap_stage1_summary.csv"), s1_summary)
    write_csv(os.path.join(out_dir, "rabasar_swap_stage1_detail.csv"), s1_detail)

    # 4. Stage 2: глубокий тюнинг ТОП-8 денойзеров (bwam_joint, loo+bias_correct, гиперпараметры)
    s2_grid = build_stage2_tuning_grid(s1_summary, catalog_by_tag)
    logger.log("SWAP", f"STAGE 2: {len(s2_grid)} tuning configs selected across top families")
    s2_summary: List[Dict[str, Any]] = []
    s2_detail: List[Dict[str, Any]] = []
    for idx, cfg in enumerate(s2_grid, 1):
        srow, drows = evaluate_cfg_full(cfg, scene_cache, syn_pack, fire_pack, dev)
        s2_summary.append(srow)
        s2_detail.extend(drows)
        logger.log(
            "SWAP",
            f"[S2 {idx:02d}/{len(s2_grid)}] {srow['config_id']:30s} | "
            f"J1={srow['judge1_score']:.3f} ({srow['pass_count_8']}/8) | J2={srow['judge2_rmse_pct']:5.2f}% | "
            f"BiasVH={srow['bias_vh_db']:+.3f} | ENL={srow['enl']:5.2f} | EPI={srow['epi']:.3f} | "
            f"Wst/Wdy={srow['static_width_px']:.2f}/{srow['dynamic_width_px']:.2f} | "
            f"Fire={srow['fire_cnr_vh']:.2f}/{srow['fire_edge_vh_db']:+.2f}dB | {srow['time_ms_avg']:.0f}ms",
        )

    write_csv(os.path.join(out_dir, "rabasar_swap_stage2_tuning.csv"), s2_summary)
    write_csv(os.path.join(out_dir, "rabasar_swap_stage2_detail.csv"), s2_detail)

    # README папки прогона
    readme_txt = (
        f"# Абляция сменного денойзера отношения RABASAR (`rabasar_swap_run_{run_id}`)\n\n"
        "Эта папка хранит **только** результаты (CSV, PNG) двухэтапной абляции замены `rpn_trigamma` "
        "внутри схемы RABASAR на 31 денойзер всех семейств репозитория + новые лог-денойзеры.\n\n"
        "- `rabasar_swap_stage1_summary.csv` — 62 конфигурации Stage 1 (31 денойзер × `am`/`loo`, `blend_super=0`).\n"
        "- `rabasar_swap_stage1_detail.csv` — детальные метрики по всем 8 сценам (`62 × 8 = 496` строк).\n"
        "- `rabasar_swap_stage2_tuning.csv` — глубокий тюнинг ТОП-8 денойзеров (`bwam_joint`, `ratio_bias_correct`, гиперпараметры).\n"
        "- `rabasar_swap_stage2_detail.csv` — детальные метрики Stage 2 по всем 8 сценам.\n"
    )
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme_txt)

    manifest = {
        "run_id": run_id,
        "output_dir": os.path.relpath(out_dir, PROJECT_DIR),
        "log_path": os.path.relpath(log_path, PROJECT_DIR),
        "stage1_configs": len(s1_summary),
        "stage2_configs": len(s2_summary),
        "stage2_grid": s2_grid,
    }
    with open(os.path.join(ABLATION_ROOT, "latest_rabasar_swap_run.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    logger.log("SWAP", f"DONE! Stage1={len(s1_summary)}, Stage2={len(s2_summary)} -> {out_dir}")


if __name__ == "__main__":
    main()
