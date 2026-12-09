# -*- coding: utf-8 -*-
"""Абляция всех оставшихся 29 методов реестра FilterRegistry (с доведением покрытия
до 100% настраиваемых операторов SAR).

Покрываемые группы:
- 10 пространственных классических/адаптивных: boxcar, median, lee, enhanced_lee,
  kuan, frost, enhanced_frost, gamma_map, j_inv_lee, dir_kuan
- 1 вариационный PDE: dpad
- 1 многовременной (со строгим holdout): tau_v
- 2 матричных: rpca_ialm, rpca_sparse
- 6 каскадов: cascade_ftv_resnet, cascade_ftv_bilateral, cascade_bilateral_ftv_bilateral,
  cascade_tau_v_p, cascade_tau_v_mulog, cascade_tau_v_srad
- 9 нейросетевых DL: resnet, mer_dense, mer_cbam, mer_res, mer_base, mer_blind,
  mer_gammamle, yolo26_s, yolo26_n
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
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

from filter_registry import FilterRegistry
import filters_proposed
import filters_suite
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
    _crop_center,
    _git_commit,
    _load_ref2_vh,
    _load_season_data,
    _metric_values,
    _run_id,
    _summarize,
)


MULTITEMP_METHODS = {"tau_v", "cascade_tau_v_p", "cascade_tau_v_mulog", "cascade_tau_v_srad"}
DL_REMAINING = (
    "resnet", "mer_dense", "mer_cbam", "mer_res", "mer_base",
    "mer_blind", "mer_gammamle", "yolo26_s", "yolo26_n",
)


def build_remaining_method_configs() -> List[Tuple[str, str, int, Dict[str, Any]]]:
    """Строит полный список экстремальных конфигураций для оставшихся 29 методов."""
    raw_configs: List[Tuple[str, str, int, Dict[str, Any]]] = []

    # 1-2. boxcar & median (default: window_size=5)
    for fid in ("boxcar", "median"):
        wins = (1, 3, 5, 7, 11, 15, 25, 45) if fid == "boxcar" else (1, 3, 5, 7, 11, 15, 21)
        for ws in wins:
            raw_configs.append(_cfg(fid, "window_sweep", window_size=ws))

    # 3-5. lee, kuan, gamma_map (default: window_size=5, looks=4.4)
    for fid in ("lee", "kuan", "gamma_map"):
        for ws in (3, 5, 7, 11, 15, 25, 45):
            raw_configs.append(_cfg(fid, "window_sweep", window_size=ws, looks=4.4))
        for lk in (0.8, 1.5, 2.5, 8.0, 16.0):
            raw_configs.append(_cfg(fid, "looks_sweep", window_size=5, looks=lk))
        for ws, lk in ((9, 2.0), (15, 2.0), (7, 1.5)):
            raw_configs.append(_cfg(fid, "joint_corners", window_size=ws, looks=lk))

    # 6. enhanced_lee (default: window_size=5, looks=4.4, damping=1.0)
    for ws in (3, 5, 7, 11, 15, 25):
        raw_configs.append(_cfg("enhanced_lee", "window_sweep", window_size=ws, looks=4.4, damping=1.0))
    for lk in (0.8, 1.5, 2.5, 8.0, 16.0):
        raw_configs.append(_cfg("enhanced_lee", "looks_sweep", window_size=5, looks=lk, damping=1.0))
    for dp in (0.2, 0.5, 2.0, 5.0, 10.0):
        raw_configs.append(_cfg("enhanced_lee", "damping_sweep", window_size=5, looks=4.4, damping=dp))
    for ws, lk, dp in ((9, 2.0, 0.5), (11, 2.0, 1.0), (7, 1.5, 0.5)):
        raw_configs.append(_cfg("enhanced_lee", "joint_corners", window_size=ws, looks=lk, damping=dp))

    # 7. frost (default: window_size=5, damping=2.0)
    for ws in (3, 5, 7, 11, 15, 21):
        raw_configs.append(_cfg("frost", "window_sweep", window_size=ws, damping=2.0))
    for dp in (0.2, 0.5, 1.0, 4.0, 8.0, 15.0):
        raw_configs.append(_cfg("frost", "damping_sweep", window_size=5, damping=dp))
    for ws, dp in ((9, 0.5), (11, 1.0), (15, 0.5)):
        raw_configs.append(_cfg("frost", "joint_corners", window_size=ws, damping=dp))

    # 8. enhanced_frost (default: window_size=5, damping=2.0, looks=4.4)
    for ws in (3, 5, 7, 11, 15, 21):
        raw_configs.append(_cfg("enhanced_frost", "window_sweep", window_size=ws, damping=2.0, looks=4.4))
    for dp in (0.2, 0.5, 1.0, 4.0, 8.0, 15.0):
        raw_configs.append(_cfg("enhanced_frost", "damping_sweep", window_size=5, damping=dp, looks=4.4))
    for lk in (0.8, 1.5, 2.5, 8.0, 16.0):
        raw_configs.append(_cfg("enhanced_frost", "looks_sweep", window_size=5, damping=2.0, looks=lk))
    for ws, dp, lk in ((9, 1.0, 2.0), (11, 0.5, 2.0)):
        raw_configs.append(_cfg("enhanced_frost", "joint_corners", window_size=ws, damping=dp, looks=lk))

    # 9. j_inv_lee (default: win=5)
    for w in (3, 5, 7, 9, 11, 15, 25, 45):
        raw_configs.append(_cfg("j_inv_lee", "win_sweep", win=w))

    # 10. dir_kuan (default: looks=4.4, win=7)
    for w in (3, 5, 7, 9, 15, 25, 41):
        raw_configs.append(_cfg("dir_kuan", "win_sweep", looks=4.4, win=w))
    for lk in (0.8, 1.5, 2.5, 8.0, 16.0):
        raw_configs.append(_cfg("dir_kuan", "looks_sweep", looks=lk, win=7))
    for w, lk in ((11, 2.0), (15, 2.0), (15, 1.5), (25, 2.0)):
        raw_configs.append(_cfg("dir_kuan", "joint_corners", looks=lk, win=w))

    # 11. dpad (default: n_iter=12, dt=0.05, looks=4.4, win=3)
    for ni in (1, 5, 12, 30, 60):
        raw_configs.append(_cfg("dpad", "n_iter_dt005", n_iter=ni, dt=0.05, looks=4.4, win=3))
        raw_configs.append(_cfg("dpad", "n_iter_dt025", n_iter=ni, dt=0.25, looks=4.4, win=3))
    for dt in (0.01, 0.15, 0.25, 0.50, 0.85):
        raw_configs.append(_cfg("dpad", "dt_sweep", n_iter=12, dt=dt, looks=4.4, win=3))
    for lk in (0.8, 2.0, 8.0):
        raw_configs.append(_cfg("dpad", "looks_sweep", n_iter=20, dt=0.25, looks=lk, win=3))
    for w in (5, 7):
        raw_configs.append(_cfg("dpad", "win_sweep", n_iter=20, dt=0.25, looks=4.4, win=w))

    # 12. tau_v (default: delta_thresh_db=2.0, win=7)
    for ddb in (0.1, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0):
        raw_configs.append(_cfg("tau_v", "delta_thresh_sweep", delta_thresh_db=ddb, win=7))
    for w in (3, 5, 15, 31, 101, 501):
        raw_configs.append(_cfg("tau_v", "win_sweep", delta_thresh_db=2.0, win=w))
    for ddb, w in ((4.0, 15), (8.0, 31), (1.0, 15)):
        raw_configs.append(_cfg("tau_v", "joint_corners", delta_thresh_db=ddb, win=w))

    # 13-14. rpca_ialm, rpca_sparse (default: max_iter=12, tol=1e-5)
    for fid in ("rpca_ialm", "rpca_sparse"):
        for mi in (1, 3, 6, 12, 20):
            raw_configs.append(_cfg(fid, "max_iter_sweep", max_iter=mi, tol=1e-5))
        for tl in (1e-3, 1e-4):
            raw_configs.append(_cfg(fid, "tol_sweep", max_iter=12, tol=tl))

    # 15. cascade_ftv_resnet (default: alpha=1.25, K=25, patch_size=256, overlap=32)
    for alpha in (0.01, 0.03, 0.08, 0.15, 0.4, 1.25, 2.5):
        raw_configs.append(_cfg("cascade_ftv_resnet", "alpha_sweep", alpha=alpha, K=25, patch_size=256, overlap=32))
    for K, ps in ((10, 256), (15, 256), (10, 128), (15, 512)):
        raw_configs.append(_cfg("cascade_ftv_resnet", "joint_corners", alpha=0.05, K=K, patch_size=ps, overlap=32))

    # 16-17. cascade_ftv_bilateral, cascade_bilateral_ftv_bilateral
    for fid in ("cascade_ftv_bilateral", "cascade_bilateral_ftv_bilateral"):
        for alpha in (0.01, 0.03, 0.08, 0.15, 0.4, 1.25, 2.5):
            raw_configs.append(_cfg(fid, "alpha_sweep", alpha=alpha, K=25, d=5, sigma_color=0.15, sigma_space=2.5))
        for alpha, K, d, sc, ss in (
            (0.05, 15, 9, 0.25, 5.0),
            (0.08, 15, 7, 0.15, 3.0),
            (0.03, 25, 13, 0.35, 8.0),
            (0.15, 10, 5, 0.08, 2.5),
        ):
            raw_configs.append(_cfg(fid, "joint_corners", alpha=alpha, K=K, d=d, sigma_color=sc, sigma_space=ss))

    # 18. cascade_tau_v_p (default: delta_thresh_db=2.0, radius=2, h_param=1.6)
    for ddb in (0.2, 1.0, 2.0, 5.0, 12.0):
        raw_configs.append(_cfg("cascade_tau_v_p", "delta_thresh_sweep", delta_thresh_db=ddb, radius=2, h_param=1.6))
    for r, h in ((1, 1.6), (3, 1.6), (4, 1.6), (2, 0.5), (2, 1.0), (2, 4.0), (3, 1.0), (3, 3.0)):
        raw_configs.append(_cfg("cascade_tau_v_p", "spatial_corners", delta_thresh_db=2.0, radius=r, h_param=h))

    # 19. cascade_tau_v_mulog (default: delta_thresh_db=2.0, lambda_tv=0.6, n_admm=5)
    for ltv in (0.02, 0.1, 0.3, 0.6, 1.5, 4.0):
        raw_configs.append(_cfg("cascade_tau_v_mulog", "lambda_tv_sweep", delta_thresh_db=2.0, lambda_tv=ltv, n_admm=5))
    for ddb, ltv, nad in ((4.0, 0.1, 5), (4.0, 0.3, 8), (1.0, 0.05, 5), (2.0, 0.1, 10)):
        raw_configs.append(_cfg("cascade_tau_v_mulog", "joint_corners", delta_thresh_db=ddb, lambda_tv=ltv, n_admm=nad))

    # 20. cascade_tau_v_srad (default: delta_thresh_db=2.0, n_iter=10, dt=0.05)
    for dt in (0.02, 0.05, 0.15, 0.30, 0.60):
        raw_configs.append(_cfg("cascade_tau_v_srad", "dt_sweep", delta_thresh_db=2.0, n_iter=10, dt=dt))
    for ddb, ni, dt in ((4.0, 15, 0.15), (4.0, 25, 0.25), (2.0, 20, 0.15), (8.0, 20, 0.20), (1.0, 10, 0.15)):
        raw_configs.append(_cfg("cascade_tau_v_srad", "joint_corners", delta_thresh_db=ddb, n_iter=ni, dt=dt))

    # 21-29. Remaining 9 DL models (default: patch_size=256, overlap=32)
    for fid in DL_REMAINING:
        for ps in (16, 32, 64, 128, 256, 512, 1024):
            raw_configs.append(_cfg(fid, "patch_no_overlap", patch_size=ps, overlap=0))
        for ov in (16, 32, 64, 128):
            raw_configs.append(_cfg(fid, "overlap_p256", patch_size=256, overlap=ov))

    seen = set()
    deduped: List[Tuple[str, str, int, Dict[str, Any]]] = []
    for filter_id, scope, crop_px, kw in raw_configs:
        key = (filter_id, crop_px, tuple(sorted(kw.items())))
        if key not in seen:
            seen.add(key)
            deduped.append((filter_id, scope, crop_px, kw))
    return deduped


def _write_summaries(output_dir: str, run_id: str, commit: str, device_name: str, rows: Sequence[Dict[str, Any]]) -> None:
    groups = _summarize(rows, ("filter_id", "filter_name", "category", "scope", "is_default", "params_json", "crop_px"))
    for record in groups:
        record.update({"run_id": run_id, "git_commit": commit, "device": device_name})
    fields = (
        "run_id", "git_commit", "device", "filter_id", "filter_name", "category", "scope",
        "is_default", "params_json", "crop_px",
        "scene_count", "completed_runs", "skipped_runs", "judge1_status", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts",
    ) + tuple(f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("mean", "median", "std"))
    _atomic_write_csv(os.path.join(output_dir, "remaining_methods_summary.csv"), groups, fields)
    best_rows = _build_best_rows(run_id, commit, groups)
    _atomic_write_csv(os.path.join(output_dir, "remaining_methods_best.csv"), best_rows, EXTRA_BEST_FIELDS)


def main() -> None:
    run_id = _run_id()
    commit = _git_commit()
    device_name = str(filters_suite.device)
    if torch.cuda.is_available():
        device_name += f" ({torch.cuda.get_device_name(0)})"

    ablation_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    output_dir = os.path.join(ablation_root, f"remaining_run_{run_id}")
    os.makedirs(output_dir, exist_ok=False)
    manifest_path = os.path.join(ablation_root, "latest_remaining_run.json")

    configs = build_remaining_method_configs()
    manifest: Dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "git_commit": commit,
        "device": device_name,
        "output_dir": os.path.relpath(output_dir, PROJECT_DIR),
        "methods": sorted({c[0] for c in configs}),
        "configs_per_scene": len(configs),
        "scene_ids": list(SCENE_IDS),
    }
    _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
    _atomic_write_json(manifest_path, manifest)

    warm = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
    for fid in DL_REMAINING + ("cascade_ftv_resnet",):
        FilterRegistry.get(fid).execute(warm, warm, patch_size=64, overlap=8, max_tiles=100000)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    rows: List[Dict[str, Any]] = []
    detail_path = os.path.join(output_dir, "remaining_methods_detail.csv")
    try:
        for sc_idx, scene_id in enumerate(SCENE_IDS, 1):
            (scene_obj, vv, vh, gt, ref2, _, stack_vv, stack_vh,
             target_index, reference_season, temporal_positions) = _load_season_data(scene_id, "spring")
            ref2_vh = _load_ref2_vh(scene_obj, reference_season, vv.shape)
            for filter_id, scope, crop_px, kw in configs:
                spec = FilterRegistry.get(filter_id)
                in_vv = _crop_center(vv, crop_px) if crop_px else vv
                in_vh = _crop_center(vh, crop_px) if crop_px else vh
                in_gt = _crop_center(gt, crop_px) if crop_px and gt is not None else gt
                in_ref2 = _crop_center(ref2, crop_px) if crop_px and ref2 is not None else ref2
                in_ref2_vh = _crop_center(ref2_vh, crop_px) if crop_px and ref2_vh is not None else ref2_vh

                exec_kw = dict(kw)
                if filter_id in MULTITEMP_METHODS:
                    # Передаём temporal_target_index и temporal_positions, чтобы
                    # tau_v и каскады не дублировали целевой кадр (весной index=1) и не
                    # принимали соседние несмежные сезоны за соседние даты.
                    exec_kw["temporal_stack_vv"] = stack_vv
                    exec_kw["temporal_stack_vh"] = stack_vh
                    exec_kw["temporal_target_index"] = target_index
                    exec_kw["temporal_positions"] = temporal_positions
                if filter_id in DL_REMAINING or filter_id == "cascade_ftv_resnet":
                    exec_kw["max_tiles"] = 100000
                    exec_kw["batch_size"] = 256 if int(kw.get("patch_size", 256)) < 64 else 32

                started = time.perf_counter()
                out_vv, out_vh = spec.execute(in_vv, in_vh, **exec_kw)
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
                    in_vv, out_vv, in_gt, in_ref2,
                    raw_vh=in_vh, filt_vh=out_vh, ref2_vh=in_ref2_vh,
                ))
                rows.append(row)

            _atomic_write_csv(detail_path, rows, EXTRA_DETAIL_FIELDS)
            _write_summaries(output_dir, run_id, commit, device_name, rows)
            print(f"Remaining ablation: сцена {sc_idx}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)

        manifest["total_rows"] = len(rows)
        manifest["status"] = "complete"
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
        _atomic_write_json(manifest_path, manifest)
        print(f"CSV remaining ablation: {output_dir}; строк={len(rows)}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
        _atomic_write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
