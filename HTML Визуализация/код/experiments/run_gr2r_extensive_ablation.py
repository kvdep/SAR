# -*- coding: utf-8 -*-
"""Экстенсивная абляция метода 42.12 (RABASAR + GR2R-Gamma NAFNet): 56 конфигураций по всем осям.

Оси абляции:
- G1: Аудит весов и утечки (old_disk in-sample vs synth_l44 vs synth_multiL vs synth_strong_tv vs 2-fold CV OOS).
- G2: Свип `alpha_split` in {0.0, 0.15, 0.25, 0.35, 0.42, 0.48} (лечение UNDER_SMOOTH).
- G3: Калибровка `looks` в Beta-split (fixed 4.4 vs auto l_ratio_eff vs ручные 2.5 / 3.16 / 6.2).
- G4: Монте-Карло сэмплирование `mc_samples` in {1, 2, 4, 8, 16} (точность vs скорость).
- G5: Суперизображение (`am`, `loo`, `bwam_glr`, `bwam_joint` при порогах 0.8/1.5/2.5, `median`) + `blend_super`.
- G6: `patch_size` (128/256/512), `ratio_bias_correct`, 2-pass GR2R (`n_passes=2`), пост-фильтрация (`post_tv_mult`, `post_bilateral_sc`).

Поддерживает `--shard k/n` для параллельного запуска на GPU.
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
PROJECT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))
for p in (PROJECT_DIR, CODE_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import WEIGHTS_DIR
import filters_suite
import filters_proposed
import filters_literature_315 as flit
import rabasar_variants as rv
from run_rabasar_deep_ablation import WEIGHTS_AB_DIR
from run_rabasar_denoiser_swap_ablation import evaluate_cfg_full, write_csv
from run_rabasar_mega_denoisers import prepare_eval_packs
from train_all_model_weights import FOLD_A_TRAIN
from train_rabasar_dl_ablation import LOGS_DIR, StructuredLogger, select_device


# Патчим resolve_weights_path в модуле swap для поддержки cv_gr2r
import run_rabasar_denoiser_swap_ablation as _swap_mod

_orig_resolve = _swap_mod.resolve_weights_path


def _resolve_with_gr2r(cfg: Dict[str, Any], sc_id: str) -> str | None:
    if cfg.get("weights_mode") == "cv_gr2r":
        if sc_id in FOLD_A_TRAIN:
            return os.path.join(WEIGHTS_AB_DIR, "gr2r_fold_b.pth")
        return os.path.join(WEIGHTS_AB_DIR, "gr2r_fold_a.pth")
    return _orig_resolve(cfg, sc_id)


_swap_mod.resolve_weights_path = _resolve_with_gr2r


def _mk(
    cid: str,
    group: str,
    super_mode: str,
    w_mode: str,
    w_path: str | None,
    leakage_free: bool,
    dkw: Dict[str, Any],
    blend_super: float = 0.0,
    ratio_bias_correct: bool = False,
    glr_thresh: float = 1.5,
) -> Dict[str, Any]:
    return {
        "id": cid,
        "family": group,
        "tag": "gr2r_ext",
        "denoiser": "gr2r_ext",
        "super_mode": super_mode,
        "blend_super": blend_super,
        "ratio_bias_correct": ratio_bias_correct,
        "glr_thresh": glr_thresh,
        "weights_mode": w_mode,
        "weights_path": w_path,
        "leakage_free": leakage_free,
        "denoiser_kwargs": dict(dkw),
    }


def build_gr2r_grid() -> List[Dict[str, Any]]:
    w_old = os.path.join(WEIGHTS_DIR, "sar_nafnet_gr2r.pth")
    w_sl44 = os.path.join(WEIGHTS_AB_DIR, "gr2r_synth_l44.pth")
    w_smul = os.path.join(WEIGHTS_AB_DIR, "gr2r_synth_multiL.pth")
    w_stv = os.path.join(WEIGHTS_AB_DIR, "gr2r_synth_strong_tv.pth")

    grid: List[Dict[str, Any]] = []

    # --- G1: Аудит весов и утечки (5 весов x loo/am = 10) ---
    for sm in ("loo", "am"):
        grid.append(_mk(f"G1_{sm}_old_disk", "G1_weights_leakage", sm, "fixed", w_old, False, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": False}))
        grid.append(_mk(f"G1_{sm}_synth_l44", "G1_weights_leakage", sm, "fixed", w_sl44, True, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": False}))
        grid.append(_mk(f"G1_{sm}_synth_multiL", "G1_weights_leakage", sm, "fixed", w_smul, True, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": True}))
        grid.append(_mk(f"G1_{sm}_synth_strong_tv", "G1_weights_leakage", sm, "fixed", w_stv, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}))
        grid.append(_mk(f"G1_{sm}_cv_oos", "G1_weights_leakage", sm, "cv_gr2r", None, True, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": True}))

    # --- G2: Свип alpha_split (лечение UNDER_SMOOTH) = 14 ---
    for alpha in (0.00, 0.15, 0.32, 0.38, 0.44, 0.49):
        a_tag = f"a{int(round(alpha * 100)):02d}"
        grid.append(_mk(f"G2_loo_old_{a_tag}", "G2_alpha_sweep", "loo", "fixed", w_old, False, {"alpha_split": alpha, "mc_samples": 4, "use_ratio_looks": True}))
        grid.append(_mk(f"G2_loo_multiL_{a_tag}", "G2_alpha_sweep", "loo", "fixed", w_smul, True, {"alpha_split": alpha, "mc_samples": 4, "use_ratio_looks": True}))
    for alpha in (0.35, 0.45):
        a_tag = f"a{int(round(alpha * 100)):02d}"
        grid.append(_mk(f"G2_loo_cv_{a_tag}", "G2_alpha_sweep", "loo", "cv_gr2r", None, True, {"alpha_split": alpha, "mc_samples": 4, "use_ratio_looks": True}))

    # --- G3: Калибровка looks в Beta-split = 6 ---
    grid.append(_mk("G3_loo_old_Lratio", "G3_looks_calib", "loo", "fixed", w_old, False, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": True}))
    grid.append(_mk("G3_loo_old_L20", "G3_looks_calib", "loo", "fixed", w_old, False, {"alpha_split": 0.35, "mc_samples": 4, "looks": 2.0}))
    grid.append(_mk("G3_loo_old_L62", "G3_looks_calib", "loo", "fixed", w_old, False, {"alpha_split": 0.35, "mc_samples": 4, "looks": 6.2}))
    grid.append(_mk("G3_loo_multiL_L22_a35", "G3_looks_calib", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "looks": 2.2}))
    grid.append(_mk("G3_loo_stv_Lratio_a40", "G3_looks_calib", "loo", "fixed", w_stv, True, {"alpha_split": 0.40, "mc_samples": 4, "use_ratio_looks": True}))
    grid.append(_mk("G3_am_stv_Lratio_a40", "G3_looks_calib", "am", "fixed", w_stv, True, {"alpha_split": 0.40, "mc_samples": 4, "use_ratio_looks": True}))

    # --- G4: Монте-Карло mc_samples (скорость vs качество) = 5 ---
    for mc in (1, 2, 8, 16):
        grid.append(_mk(f"G4_loo_multiL_mc{mc:02d}", "G4_mc_samples", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": mc, "use_ratio_looks": True}))
    grid.append(_mk("G4_loo_old_mc08_a35", "G4_mc_samples", "loo", "fixed", w_old, False, {"alpha_split": 0.35, "mc_samples": 8, "use_ratio_looks": True}))

    # --- G5: Суперизображение и blend_super = 10 ---
    grid.append(_mk("G5_bwamglr15_multiL_a35", "G5_super_mode", "bwam_glr", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=1.5))
    grid.append(_mk("G5_bwamj08_multiL_a35", "G5_super_mode", "bwam_joint", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=0.8))
    grid.append(_mk("G5_bwamj15_multiL_a35", "G5_super_mode", "bwam_joint", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=1.5))
    grid.append(_mk("G5_bwamj25_multiL_a35", "G5_super_mode", "bwam_joint", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=2.5))
    grid.append(_mk("G5_median_multiL_a35", "G5_super_mode", "median", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}))
    grid.append(_mk("G5_bwamj15_stv_a35", "G5_super_mode", "bwam_joint", "fixed", w_stv, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=1.5))
    grid.append(_mk("G5_bwamj15_cv_a35", "G5_super_mode", "bwam_joint", "cv_gr2r", None, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=1.5))
    grid.append(_mk("G5_bwamj15_old_a35", "G5_super_mode", "bwam_joint", "fixed", w_old, False, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, glr_thresh=1.5))
    grid.append(_mk("G5_loo_multiL_b010", "G5_super_mode", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, blend_super=0.10))
    grid.append(_mk("G5_loo_multiL_b025", "G5_super_mode", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, blend_super=0.25))

    # --- G6: Тайлинг, коррекция смещения, 2-pass и гибридный пост-фильтр = 11 ---
    grid.append(_mk("G6_loo_multiL_ps128", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True, "patch_size": 128, "overlap": 24}))
    grid.append(_mk("G6_loo_multiL_ps512", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True, "patch_size": 512, "overlap": 48}))
    grid.append(_mk("G6_loo_multiL_bc", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True}, ratio_bias_correct=True))
    grid.append(_mk("G6_loo_multiL_2pass_a25", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": True, "n_passes": 2}))
    grid.append(_mk("G6_loo_multiL_2pass_a35", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.35, "mc_samples": 4, "use_ratio_looks": True, "n_passes": 2}))
    grid.append(_mk("G6_loo_old_2pass_a25", "G6_post_tiling", "loo", "fixed", w_old, False, {"alpha_split": 0.25, "mc_samples": 4, "use_ratio_looks": True, "n_passes": 2}))
    grid.append(_mk("G6_loo_multiL_postTV20", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.30, "mc_samples": 4, "use_ratio_looks": True, "post_tv_mult": 0.20}))
    grid.append(_mk("G6_loo_multiL_postTV35", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.30, "mc_samples": 4, "use_ratio_looks": True, "post_tv_mult": 0.35}))
    grid.append(_mk("G6_loo_cv_postTV30", "G6_post_tiling", "loo", "cv_gr2r", None, True, {"alpha_split": 0.30, "mc_samples": 4, "use_ratio_looks": True, "post_tv_mult": 0.30}))
    grid.append(_mk("G6_bwamj_multiL_postTV30", "G6_post_tiling", "bwam_joint", "fixed", w_smul, True, {"alpha_split": 0.30, "mc_samples": 4, "use_ratio_looks": True, "post_tv_mult": 0.30}, glr_thresh=1.5))
    grid.append(_mk("G6_loo_multiL_postBil30", "G6_post_tiling", "loo", "fixed", w_smul, True, {"alpha_split": 0.30, "mc_samples": 4, "use_ratio_looks": True, "post_bilateral_sc": 0.30}))

    return grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=str, default="1/1")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    k_str, n_str = args.shard.split("/")
    k_idx, n_shards = int(k_str), int(n_str)

    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    os.makedirs(args.out_dir, exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGS_DIR, f"gr2r_ext_s{k_idx}of{n_shards}_{run_id}.log")
    logger = StructuredLogger(log_path, {"G4212": os.path.abspath(__file__)})

    grid = build_gr2r_grid()
    my_grid = [cfg for i, cfg in enumerate(grid) if (i % n_shards) == (k_idx - 1)]
    logger.log("G4212", f"START GR2R extensive shard {k_idx}/{n_shards}: {len(my_grid)}/{len(grid)} configs on {dev}")

    scene_cache, syn_pack, fire_pack = prepare_eval_packs()
    s_rows, d_rows = [], []
    for idx, cfg in enumerate(my_grid, 1):
        try:
            srow, drows = evaluate_cfg_full(cfg, scene_cache, syn_pack, fire_pack, dev)
            s_rows.append(srow)
            d_rows.extend(drows)
            logger.log(
                "G4212",
                f"[S{k_idx} {idx:02d}/{len(my_grid)}] {srow['config_id']:28s} | "
                f"J1={srow['judge1_score']:.3f}({srow['pass_count_8']}/8) | J2={srow['judge2_rmse_pct']:5.2f}% | "
                f"BV/BH={srow['bias_vv_db']:+.3f}/{srow['bias_vh_db']:+.3f} | ENL={srow['enl']:5.2f} | "
                f"drho={srow['d_rho']:+.3f} | Wdy={srow['dynamic_width_px']:.2f} | "
                f"Fire={srow['fire_cnr_vh']:.2f}/{srow['fire_edge_vh_db']:+.2f} | {srow['time_ms_avg']:.0f}ms",
            )
        except Exception as exc:
            logger.log("G4212", f"[ERR] {cfg['id']}: {exc}")

    write_csv(os.path.join(args.out_dir, f"gr2r_ext_summary_shard{k_idx}.csv"), s_rows)
    write_csv(os.path.join(args.out_dir, f"gr2r_ext_detail_shard{k_idx}.csv"), d_rows)
    logger.log("G4212", f"DONE shard {k_idx}/{n_shards}: {len(s_rows)} ok")


if __name__ == "__main__":
    main()
