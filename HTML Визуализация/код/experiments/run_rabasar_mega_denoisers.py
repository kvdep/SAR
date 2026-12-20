# -*- coding: utf-8 -*-
"""Мега-скрининг ВСЕХ 30 НОВЫХ денойзеров отношения (8 оставшихся FilterRegistry + 20 новых из
rabasar_extra_denoisers + 2 гибрида) x 2 режима суперизображения (am, loo) = 60 конфигураций
на всех 8 сценах + аудит границ + симуляция пожара.

Поддерживает `--shard k/n` для параллельного запуска на RTX 3080 (8.4 GB VRAM) + 32 CPU ядрах.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
from typing import Any, Dict, List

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
import filters_suite
import filters_proposed
import filters_literature_315 as flit
import rabasar_variants as rv
from run_rabasar_deep_ablation import ABLATION_ROOT, sobel_mag_db
from run_rabasar_denoiser_swap_ablation import evaluate_cfg_full, write_csv
from temporal_holdout import split_temporal_holdout
from train_all_model_weights import ALL_SCENES, generate_correlated_s1_speckle
from train_rabasar_dl_ablation import LOGS_DIR, StructuredLogger, select_device


def build_mega_catalog() -> List[Dict[str, Any]]:
    """30 новых денойзеров (не входивших в первую 31-денойзерную абляцию)."""
    return [
        # --- Оставшиеся 8 из FilterRegistry ---
        {"tag": "median_5x5", "family": "2_classical", "denoiser": "median", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "kuan", "family": "2_classical", "denoiser": "kuan", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "frost", "family": "2_classical", "denoiser": "frost", "denoiser_kwargs": {"window_size": 5}, "leakage_free": True},
        {"tag": "sdd_ql", "family": "4_variational", "denoiser": "sdd_ql", "leakage_free": True},
        {"tag": "rpca_ialm", "family": "6_matrix_lowrank", "denoiser": "rpca_ialm", "leakage_free": True},
        {"tag": "mer_res", "family": "1_dl_other", "denoiser": "mer_res", "leakage_free": False},
        {"tag": "mer_gammamle", "family": "1_dl_other", "denoiser": "mer_gammamle", "leakage_free": False},
        {"tag": "yolo26_s", "family": "1_dl_other", "denoiser": "yolo26_s", "leakage_free": False},
        # --- 6 новых локальных / робастных в лог-пространстве ---
        {"tag": "log_wiener", "family": "2_classical", "denoiser": "log_wiener", "denoiser_kwargs": {"win": 5, "noise_mult": 1.0}, "leakage_free": True},
        {"tag": "log_trimmed_mean", "family": "2_classical", "denoiser": "log_trimmed_mean", "denoiser_kwargs": {"win": 5, "trim_frac": 0.20}, "leakage_free": True},
        {"tag": "log_huber_irls", "family": "2_classical", "denoiser": "log_huber_irls", "denoiser_kwargs": {"win": 5, "n_iter": 4, "delta_mult": 1.0}, "leakage_free": True},
        {"tag": "log_kuwahara", "family": "2_classical", "denoiser": "log_kuwahara", "denoiser_kwargs": {"radius": 2}, "leakage_free": True},
        {"tag": "log_aniso_gauss", "family": "4_variational", "denoiser": "log_aniso_gauss", "denoiser_kwargs": {"n_iter": 8, "kappa_mult": 1.2}, "leakage_free": True},
        {"tag": "log_rolling_guidance", "family": "5_log_zfisher", "denoiser": "log_rolling_guidance", "denoiser_kwargs": {"sigma_s": 2.0, "sigma_r_mult": 0.9, "n_iter": 3}, "leakage_free": True},
        # --- 6 новых частотных / вейвлетных / WLS ---
        {"tag": "log_swt_bayes", "family": "7_wavelet_freq", "denoiser": "log_swt_bayes", "denoiser_kwargs": {"wavelet": "db4", "level": 3, "thresh_mult": 1.0}, "leakage_free": True},
        {"tag": "log_swt_bivariate", "family": "7_wavelet_freq", "denoiser": "log_swt_bivariate", "denoiser_kwargs": {"wavelet": "sym4", "level": 3, "win": 7, "thresh_mult": 1.0}, "leakage_free": True},
        {"tag": "log_fft_wiener", "family": "7_wavelet_freq", "denoiser": "log_fft_wiener", "denoiser_kwargs": {"noise_mult": 1.0}, "leakage_free": True},
        {"tag": "log_dct_hard", "family": "7_wavelet_freq", "denoiser": "log_dct_hard", "denoiser_kwargs": {"block": 8, "step": 2, "thresh_mult": 2.4}, "leakage_free": True},
        {"tag": "log_laplacian_pyr", "family": "7_wavelet_freq", "denoiser": "log_laplacian_pyr", "denoiser_kwargs": {"levels": 3, "thresh_mult": 1.1}, "leakage_free": True},
        {"tag": "log_wls", "family": "4_variational", "denoiser": "log_wls", "denoiser_kwargs": {"lam": 0.6, "alpha": 1.2}, "leakage_free": True},
        # --- 5 новых вариационных / оптимизационных GPU ---
        {"tag": "log_tv_chambolle", "family": "4_variational", "denoiser": "log_tv_chambolle", "denoiser_kwargs": {"weight_mult": 0.75, "n_iter": 35}, "leakage_free": True},
        {"tag": "log_huber_tv", "family": "4_variational", "denoiser": "log_huber_tv", "denoiser_kwargs": {"weight_mult": 0.85, "huber_eps": 0.08, "n_iter": 40}, "leakage_free": True},
        {"tag": "log_tgv", "family": "4_variational", "denoiser": "log_tgv", "denoiser_kwargs": {"alpha1_mult": 0.75, "alpha0_ratio": 2.0, "n_iter": 45}, "leakage_free": True},
        {"tag": "log_l0_gradient", "family": "4_variational", "denoiser": "log_l0_gradient", "denoiser_kwargs": {"lam_mult": 0.14, "kappa": 2.0}, "leakage_free": True},
        {"tag": "rulog_tv_gpu", "family": "5_log_zfisher", "denoiser": "rulog_tv_gpu", "denoiser_kwargs": {"n_admm": 8, "n_newton": 6, "tv_mult": 0.65}, "leakage_free": True},
        # --- 3 новых нелокальных / низкоранговых GPU ---
        {"tag": "log_nlm_gpu", "family": "3_nonlocal", "denoiser": "log_nlm_gpu", "denoiser_kwargs": {"patch_rad": 2, "search_rad": 5, "h_mult": 0.90}, "leakage_free": True},
        {"tag": "log_wnnm_lite", "family": "6_matrix_lowrank", "denoiser": "log_wnnm_lite", "denoiser_kwargs": {"patch": 5, "stride": 3, "c_mult": 1.15}, "leakage_free": True},
        {"tag": "log_patch_pca", "family": "6_matrix_lowrank", "denoiser": "log_patch_pca", "denoiser_kwargs": {"patch": 5, "stride": 3, "mp_mult": 1.05}, "leakage_free": True},
        # --- 2 гибридных каскада ---
        {"tag": "hybrid_ftv_nlm", "family": "8_hybrid", "denoiser": "hybrid_ftv_nlm", "denoiser_kwargs": {"h_mult": 0.70, "tv_mult": 0.35}, "leakage_free": True},
        {"tag": "hybrid_gr2r_tv", "family": "8_hybrid", "denoiser": "hybrid_gr2r_tv", "denoiser_kwargs": {"alpha_split": 0.30, "mc_samples": 4, "tv_mult": 0.45}, "leakage_free": False},
    ]


def build_mega_grid() -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for item in build_mega_catalog():
        for sm in ("am", "loo"):
            cfg = dict(item)
            cfg["id"] = f"M1_{sm}_{item['tag']}"
            cfg["super_mode"] = sm
            cfg["blend_super"] = 0.0
            cfg["ratio_bias_correct"] = False
            grid.append(cfg)
    return grid


def prepare_eval_packs():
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

    rng_syn = np.random.default_rng(2026)
    P = 256
    clean_st = np.full((P, P), 0.05, dtype=np.float32)
    clean_st[:, 128:] = 0.20
    clean_bg = np.full((P, P), 0.05, dtype=np.float32)
    syn_pack = {
        "clean_st": clean_st, "clean_bg": clean_bg,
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
    return scene_cache, syn_pack, fire_pack


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=str, default="1/1", help="Шард k/n (например 1/2, 2/2)")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    k_str, n_str = args.shard.split("/")
    k_idx, n_shards = int(k_str), int(n_str)

    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    os.makedirs(args.out_dir, exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGS_DIR, f"rabasar_mega_s{k_idx}of{n_shards}_{run_id}.log")
    logger = StructuredLogger(log_path, {"MEGA": os.path.abspath(__file__)})

    grid = build_mega_grid()
    my_grid = [cfg for i, cfg in enumerate(grid) if (i % n_shards) == (k_idx - 1)]
    logger.log("MEGA", f"START shard {k_idx}/{n_shards}: {len(my_grid)}/{len(grid)} configs on {dev}")

    scene_cache, syn_pack, fire_pack = prepare_eval_packs()
    s_rows, d_rows = [], []
    for idx, cfg in enumerate(my_grid, 1):
        try:
            srow, drows = evaluate_cfg_full(cfg, scene_cache, syn_pack, fire_pack, dev)
            s_rows.append(srow)
            d_rows.extend(drows)
            logger.log(
                "MEGA",
                f"[S{k_idx} {idx:02d}/{len(my_grid)}] {srow['config_id']:28s} | "
                f"J1={srow['judge1_score']:.3f}({srow['pass_count_8']}/8) | J2={srow['judge2_rmse_pct']:5.2f}% | "
                f"BH={srow['bias_vh_db']:+.3f} | ENL={srow['enl']:5.2f} | EPI={srow['epi']:.3f} | "
                f"Wdy={srow['dynamic_width_px']:.2f} | Fire={srow['fire_cnr_vh']:.2f}/{srow['fire_edge_vh_db']:+.2f} | {srow['time_ms_avg']:.0f}ms",
            )
        except Exception as exc:
            logger.log("MEGA", f"[ERR] {cfg['id']}: {exc}")

    write_csv(os.path.join(args.out_dir, f"mega_summary_shard{k_idx}.csv"), s_rows)
    write_csv(os.path.join(args.out_dir, f"mega_detail_shard{k_idx}.csv"), d_rows)
    logger.log("MEGA", f"DONE shard {k_idx}/{n_shards}: {len(s_rows)} ok")


if __name__ == "__main__":
    main()
