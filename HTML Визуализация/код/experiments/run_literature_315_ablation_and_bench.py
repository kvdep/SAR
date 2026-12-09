# -*- coding: utf-8 -*-
"""Оценка 7 новых методов из анализа 315 статей (sd_nagao, gli_rtde, aitv_sar,
cf_nls_yj, gr2r_gamma, rpn_trigamma, rabasar_dl):
1. Базовый бенчмарк по всем 8 сценам (строгий holdout для rabasar_dl) с объединением
   в all_scenes_eval_results.json и overall_average_eval_results.json (49 фильтров).
2. Экстремальная абляция гиперпараметров (85 конфигураций x 8 сцен = 680 прогонов)
   в HTML Визуализация/результаты_фильтрации/ablation/lit315_run_<id>/ и latest_lit315_run.json.
"""

from __future__ import annotations

from collections import Counter
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
PROJECT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from config import SCENES_REGISTRY, load_scene_rasters
from filter_registry import FilterRegistry, aggregate_judge1_summary, compute_metrics
import filters_suite
from temporal_holdout import split_temporal_holdout
from run_extra_methods_ablation import (
    EXTRA_BEST_FIELDS,
    EXTRA_DETAIL_FIELDS,
    _build_best_rows,
    _cfg,
    _is_default_config,
    _params_str,
)
from run_filter_ablation import (
    SCENE_IDS,
    SUMMARY_METRICS,
    _atomic_write_csv,
    _atomic_write_json,
    _git_commit,
    _load_ref2_vh,
    _load_season_data,
    _metric_values,
    _run_id,
    _summarize,
)


LIT_7_METHODS = (
    "sd_nagao",
    "gli_rtde",
    "aitv_sar",
    "cf_nls_yj",
    "gr2r_gamma",
    "rpn_trigamma",
    "rabasar_dl",
)


def build_lit315_configs() -> List[Tuple[str, str, int, Dict[str, Any]]]:
    raw: List[Tuple[str, str, int, Dict[str, Any]]] = []

    # 36. sd_nagao (default: looks=4.4, alpha_sig=0.20, dist_type="hellinger", win=5)
    for dt in ("hellinger", "kl"):
        for w in (5, 7):
            for asig in (0.05, 0.20, 0.50, 0.85):
                raw.append(_cfg("sd_nagao", f"{dt}_w{w}", looks=4.4, alpha_sig=asig, dist_type=dt, win=w))
    for lk in (1.5, 2.5, 8.0):
        raw.append(_cfg("sd_nagao", "looks_sweep", looks=lk, alpha_sig=0.20, dist_type="hellinger", win=5))

    # 37. gli_rtde (default: n_iter=20, dt=0.20, gamma_damp=3.0, nu=1.5, edge_k=0.15)
    for ni in (5, 20, 45, 80):
        raw.append(_cfg("gli_rtde", "n_iter_sweep", n_iter=ni, dt=0.20, gamma_damp=3.0, nu=1.5, edge_k=0.15))
    for dt in (0.05, 0.35, 0.50):
        raw.append(_cfg("gli_rtde", "dt_sweep", n_iter=35, dt=dt, gamma_damp=3.0, nu=1.5, edge_k=0.15))
    for ek in (0.04, 0.15, 0.40, 1.0):
        raw.append(_cfg("gli_rtde", "edge_k_sweep", n_iter=45, dt=0.30, gamma_damp=2.0, nu=1.5, edge_k=ek))
    for gd, nu in ((0.5, 1.0), (8.0, 2.5), (1.5, 1.0)):
        raw.append(_cfg("gli_rtde", "joint_corners", n_iter=60, dt=0.35, gamma_damp=gd, nu=nu, edge_k=0.40))

    # 38. aitv_sar (default: lambda_tv=0.35, alpha_ai=0.30, n_admm=12, looks=4.4)
    for ltv in (0.05, 0.15, 0.35, 0.80, 1.80, 3.50):
        raw.append(_cfg("aitv_sar", "lambda_tv_sweep", lambda_tv=ltv, alpha_ai=0.30, n_admm=12, looks=4.4))
    for aai in (0.0, 0.15, 0.50, 0.85):
        raw.append(_cfg("aitv_sar", "alpha_ai_sweep", lambda_tv=0.80, alpha_ai=aai, n_admm=12, looks=4.4))
    for ltv, aai, nad in ((1.20, 0.50, 20), (0.60, 0.10, 20)):
        raw.append(_cfg("aitv_sar", "joint_corners", lambda_tv=ltv, alpha_ai=aai, n_admm=nad, looks=4.4))

    # 39. cf_nls_yj (default: looks=4.4, n_iter=3, patch_size=7, radius=8, k_sim=16)
    for lk in (1.5, 2.5, 4.4, 8.0):
        raw.append(_cfg("cf_nls_yj", "looks_sweep", looks=lk, n_iter=3, patch_size=7, radius=8, k_sim=16))
    for ni in (1, 3, 5):
        raw.append(_cfg("cf_nls_yj", "n_iter_sweep", looks=2.5, n_iter=ni, patch_size=7, radius=8, k_sim=16))
    for ps, ks in ((5, 12), (9, 20), (7, 24)):
        raw.append(_cfg("cf_nls_yj", "patch_k_corners", looks=2.5, n_iter=4, patch_size=ps, radius=8, k_sim=ks))

    # 40. gr2r_gamma (default: patch_size=256, overlap=32, alpha_split=0.15, mc_samples=4)
    for aspl, mcs in ((0.0, 1), (0.05, 4), (0.15, 4), (0.25, 6), (0.10, 8)):
        raw.append(_cfg("gr2r_gamma", "beta_mc_sweep", patch_size=256, overlap=32, alpha_split=aspl, mc_samples=mcs))
    for ps, ov in ((64, 16), (128, 32), (512, 0), (1024, 0)):
        raw.append(_cfg("gr2r_gamma", "patch_sweep", patch_size=ps, overlap=ov, alpha_split=0.0, mc_samples=1))

    # 41. rpn_trigamma (default: patch_size=256, overlap=32)
    for ps, ov in ((32, 0), (64, 0), (64, 16), (128, 32), (256, 0), (256, 32), (512, 0), (1024, 0)):
        raw.append(_cfg("rpn_trigamma", "patch_sweep", patch_size=ps, overlap=ov))

    # 42. rabasar_dl (default: temporal_count=0, blend_super=0.25)
    for bs in (0.0, 0.25, 0.60, 1.0):
        raw.append(_cfg("rabasar_dl", "blend_sweep", temporal_count=0, blend_super=bs))
    for tc, bs in ((2, 0.25), (2, 0.0), (1, 0.0)):
        raw.append(_cfg("rabasar_dl", "temporal_count_sweep", temporal_count=tc, blend_super=bs))

    seen = set()
    deduped = []
    for fid, scope, crop_px, kw in raw:
        key = (fid, crop_px, tuple(sorted(kw.items())))
        if key not in seen:
            seen.add(key)
            deduped.append((fid, scope, crop_px, kw))
    return deduped


def update_8_scene_benchmarks() -> None:
    """Оценивает 7 новых методов (default kwargs) по всем 8 сценам и объединяет с 42 базовыми -> 49."""
    all_scenes_path = os.path.join(PROJECT_DIR, "all_scenes_eval_results.json")
    overall_path = os.path.join(PROJECT_DIR, "overall_average_eval_results.json")
    with open(all_scenes_path, encoding="utf-8") as f:
        all_scenes_data = json.load(f)

    scenes = list(SCENES_REGISTRY.keys())
    for sc_id in scenes:
        sc = SCENES_REGISTRY[sc_id]
        vv, vh, _, gt_vv, _ = load_scene_rasters(sc, "spring")
        H, W = vv.shape

        s_data = np.load(sc.seasons_file) if os.path.exists(sc.seasons_file) else None
        stack_names, raw_vv, raw_vh = [], [], []
        if s_data is not None:
            for s in ("winter", "spring", "summer", "autumn"):
                if f"{s}_vv" in s_data and f"{s}_vh" in s_data:
                    stack_names.append(s)
                    raw_vv.append(s_data[f"{s}_vv"].astype(np.float32))
                    raw_vh.append(s_data[f"{s}_vh"].astype(np.float32))

        input_seasons, reference_season = split_temporal_holdout(stack_names, "spring")
        season_indices = {name: idx for idx, name in enumerate(stack_names)}
        stack_vv, stack_vh = [], []
        for s in input_seasons:
            idx = season_indices[s]
            av, ah = raw_vv[idx], raw_vh[idx]
            if av.shape != (H, W):
                av = np.array(Image.fromarray(av).resize((W, H), Image.Resampling.BILINEAR))
                ah = np.array(Image.fromarray(ah).resize((W, H), Image.Resampling.BILINEAR))
            stack_vv.append(av)
            stack_vh.append(ah)
        t_target = input_seasons.index("spring") if "spring" in input_seasons else None
        temporal_positions = [season_indices[s] for s in input_seasons]
        ref2_vv = None
        ref2_vh = None
        if reference_season is not None and s_data is not None:
            if f"{reference_season}_vv" in s_data:
                arr_ref = s_data[f"{reference_season}_vv"].astype(np.float32)
                if arr_ref.shape != (H, W):
                    arr_ref = np.array(Image.fromarray(arr_ref).resize((W, H), Image.Resampling.BILINEAR))
                ref2_vv = arr_ref
            if f"{reference_season}_vh" in s_data:
                arr_ref_vh = s_data[f"{reference_season}_vh"].astype(np.float32)
                if arr_ref_vh.shape != (H, W):
                    arr_ref_vh = np.array(Image.fromarray(arr_ref_vh).resize((W, H), Image.Resampling.BILINEAR))
                ref2_vh = arr_ref_vh

        for fid in LIT_7_METHODS:
            spec = FilterRegistry.get(fid)
            exec_kw = {"temporal_stack_vv": stack_vv, "temporal_stack_vh": stack_vh}
            if t_target is not None:
                exec_kw["temporal_target_index"] = t_target
                exec_kw["temporal_positions"] = temporal_positions
            spec.execute(vv, vh, **exec_kw)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times = []
            out_vv, out_vh = vv, vh
            for _ in range(3):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_vv, out_vh = spec.execute(vv, vh, **exec_kw)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            m = compute_metrics(
                vv, out_vv, gt_lin=gt_vv, looks=4.4, ref2_lin=ref2_vv,
                raw_vh=vh, filt_vh=out_vh, ref2_vh=ref2_vh,
            )
            m["speed_sec"] = float(np.median(times))
            m["filter_id"] = fid
            m["name"] = spec.name
            m["category"] = spec.category
            all_scenes_data[sc_id][fid] = m
        print(f"[Bench 7] Сцена {sc_id} завершена.", flush=True)

    _atomic_write_json(all_scenes_path, all_scenes_data)

    avg_results = {}
    for fid, spec in FilterRegistry.list_all().items():
        if not all(fid in all_scenes_data[s] for s in scenes):
            continue
        psnrs = [all_scenes_data[s][fid]["psnr"] for s in scenes if all_scenes_data[s][fid].get("psnr") is not None]
        ssims = [all_scenes_data[s][fid]["ssim"] for s in scenes if all_scenes_data[s][fid].get("ssim") is not None]
        # Используем aggregate_judge1_summary (MIXED при равенстве частот) + непрерывный score.
        j1_summary = aggregate_judge1_summary(
            [all_scenes_data[s][fid]["judge1_status"] for s in scenes],
            scores=[all_scenes_data[s][fid].get("judge1_score", 0.0) for s in scenes],
        )
        vh_scores = [all_scenes_data[s][fid].get("vh_judge1_score") for s in scenes if all_scenes_data[s][fid].get("vh_judge1_score") is not None]
        vh_biases = [all_scenes_data[s][fid].get("vh_bias_db") for s in scenes if all_scenes_data[s][fid].get("vh_bias_db") is not None]
        vh_statuses = [all_scenes_data[s][fid].get("vh_judge1_status") for s in scenes if all_scenes_data[s][fid].get("vh_judge1_status")]
        vh_agg = aggregate_judge1_summary(vh_statuses, scores=vh_scores) if vh_statuses else None
        avg_results[fid] = {
            "filter_id": fid,
            "name": spec.name,
            "category": spec.category,
            "speed_sec": float(np.mean([all_scenes_data[s][fid]["speed_sec"] for s in scenes])),
            "judge1_status": j1_summary["judge1_status"],
            "judge1_score": j1_summary["judge1_score"],
            "judge1_pass_rate": j1_summary["judge1_pass_rate"],
            "judge1_pass_count": j1_summary["judge1_pass_count"],
            "judge2_rmse_pct": float(np.mean([all_scenes_data[s][fid]["judge2_rmse_pct"] for s in scenes])),
            "judge2_mse_ln": float(np.mean([all_scenes_data[s][fid]["judge2_mse_ln"] for s in scenes])),
            "judge1_bias_db": float(np.mean([all_scenes_data[s][fid]["judge1_bias_db"] for s in scenes])),
            "judge1_var_ln_r": float(np.mean([all_scenes_data[s][fid]["judge1_var_ln_r"] for s in scenes])),
            "judge1_psi1_target": float(np.mean([all_scenes_data[s][fid]["judge1_psi1_target"] for s in scenes])),
            "judge1_d_rho": float(np.mean([all_scenes_data[s][fid]["judge1_d_rho"] for s in scenes])),
            "looks_est": float(np.mean([all_scenes_data[s][fid]["looks_est"] for s in scenes])),
            "enl": float(np.mean([all_scenes_data[s][fid]["enl"] for s in scenes])),
            "epi": float(np.mean([all_scenes_data[s][fid]["epi"] for s in scenes])),
            "bias_db": float(np.mean([all_scenes_data[s][fid]["bias_db"] for s in scenes])),
            "ssi": float(np.mean([all_scenes_data[s][fid]["ssi"] for s in scenes])),
            "smpi": float(np.mean([all_scenes_data[s][fid]["smpi"] for s in scenes])),
            "ratio_var": float(np.mean([all_scenes_data[s][fid]["ratio_var"] for s in scenes])),
            "moran_i": float(np.mean([all_scenes_data[s][fid]["moran_i"] for s in scenes])),
            "valid_frac": float(np.mean([all_scenes_data[s][fid].get("valid_frac", 1.0) for s in scenes])),
            "vh_judge1_status": vh_agg["judge1_status"] if vh_agg else "N/A",
            "vh_judge1_score": float(np.mean(vh_scores)) if vh_scores else None,
            "vh_bias_db": float(np.mean(vh_biases)) if vh_biases else None,
            "psnr": float(np.mean(psnrs)) if psnrs else None,
            "ssim": float(np.mean(ssims)) if ssims else None,
        }
    _atomic_write_json(overall_path, avg_results)
    print(f"[Bench 7] Обновлены JSON для {len(avg_results)} методов.", flush=True)


def run_ablation() -> None:
    run_id = _run_id()
    commit = _git_commit()
    device_name = str(filters_suite.device)
    if torch.cuda.is_available():
        device_name += f" ({torch.cuda.get_device_name(0)})"

    ablation_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    output_dir = os.path.join(ablation_root, f"lit315_run_{run_id}")
    os.makedirs(output_dir, exist_ok=False)
    manifest_path = os.path.join(ablation_root, "latest_lit315_run.json")

    configs = build_lit315_configs()
    manifest: Dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "git_commit": commit,
        "device": device_name,
        "output_dir": os.path.relpath(output_dir, PROJECT_DIR),
        "methods": list(LIT_7_METHODS),
        "configs_per_scene": len(configs),
        "scene_ids": list(SCENE_IDS),
    }
    _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
    _atomic_write_json(manifest_path, manifest)

    rows: List[Dict[str, Any]] = []
    detail_path = os.path.join(output_dir, "lit315_methods_detail.csv")
    fields = (
        "run_id", "git_commit", "device", "filter_id", "filter_name", "category", "scope",
        "is_default", "params_json", "crop_px",
        "scene_count", "completed_runs", "skipped_runs", "judge1_status", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts",
    ) + tuple(f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("mean", "median", "std"))

    try:
        for sc_idx, scene_id in enumerate(SCENE_IDS, 1):
            (scene_obj, vv, vh, gt, ref2, _, stack_vv, stack_vh,
             target_index, reference_season, temporal_positions) = _load_season_data(scene_id, "spring")
            ref2_vh = _load_ref2_vh(scene_obj, reference_season, vv.shape)
            for filter_id, scope, crop_px, kw in configs:
                spec = FilterRegistry.get(filter_id)
                exec_kw = dict(kw)
                if filter_id == "rabasar_dl":
                    exec_kw["temporal_stack_vv"] = stack_vv
                    exec_kw["temporal_stack_vh"] = stack_vh
                    exec_kw["temporal_target_index"] = target_index
                    exec_kw["temporal_positions"] = temporal_positions
                if filter_id in ("gr2r_gamma", "rpn_trigamma"):
                    exec_kw["max_tiles"] = 100000

                started = time.perf_counter()
                out_vv, out_vh = spec.execute(vv, vh, **exec_kw)
                if spec.is_gpu and torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started

                row = {
                    "run_id": run_id,
                    "git_commit": commit,
                    "device": device_name,
                    "scene_id": scene_id,
                    "season": "spring",
                    "filter_id": filter_id,
                    "filter_name": spec.name,
                    "category": spec.category,
                    "scope": scope,
                    "is_default": _is_default_config(spec.default_kwargs, kw, crop_px),
                    "params_json": _params_str(kw),
                    "crop_px": crop_px,
                    "run_status": "OK",
                    "elapsed_seconds": elapsed,
                }
                row.update(_metric_values(
                    vv, out_vv, gt, ref2,
                    raw_vh=vh, filt_vh=out_vh, ref2_vh=ref2_vh,
                ))
                rows.append(row)

            _atomic_write_csv(detail_path, rows, EXTRA_DETAIL_FIELDS)
            groups = _summarize(rows, ("filter_id", "filter_name", "category", "scope", "is_default", "params_json", "crop_px"))
            for rec in groups:
                rec.update({"run_id": run_id, "git_commit": commit, "device": device_name})
            _atomic_write_csv(os.path.join(output_dir, "lit315_methods_summary.csv"), groups, fields)
            best_rows = _build_best_rows(run_id, commit, groups)
            _atomic_write_csv(os.path.join(output_dir, "lit315_methods_best.csv"), best_rows, EXTRA_BEST_FIELDS)
            print(f"Lit315 ablation: сцена {sc_idx}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)

        manifest["total_rows"] = len(rows)
        manifest["status"] = "complete"
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
        _atomic_write_json(manifest_path, manifest)
        print(f"[DONE] Lit315 ablation: {output_dir}; строк={len(rows)}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
        _atomic_write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    update_8_scene_benchmarks()
    run_ablation()
