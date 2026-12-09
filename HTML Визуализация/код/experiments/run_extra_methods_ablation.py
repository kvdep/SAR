# -*- coding: utf-8 -*-
"""Расширенная абляция 10 не-Quegan и не-MERLIN методов фильтрации SAR по всему
диапазону параметров (включая экстремальные значения).

Выбранные 10 методов охватывают все оставшиеся классы (spatial, variational, dl)
и все ключевые диагностические режимы таблицы бенчмарка:
1. tau_p          (лидер PASS среди не-DL)
2. ppb_gamma      (почти PASS по d_rho, деградирует по IDENTITY_DEGEN на дефолте)
3. guided_nlm     (пограничный d_rho = +0.115)
4. bilateral      (быстрая база топ-каскада)
5. wavelet_bayes  (единственный UNDER_SMOOTH метод)
6. joint_ftv      (быстрый вариационный GPU-решатель с RATIO_EXPLODE)
7. mulog_tv       (наихудшие RMSE и EPI=1.237 в вариационном классе)
8. sdd_ql         (вариационный метод с RATIO_EXPLODE)
9. srad           (PDE-диффузия в IDENTITY_DEGEN из-за малого dt)
10. restormer     (флагманский трансформер класса DL)
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
from filter_registry import aggregate_judge1_summary
from run_filter_ablation import (
    METRIC_COLUMNS,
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


EXTRA_DETAIL_FIELDS = (
    "run_id", "git_commit", "device", "scene_id", "season",
    "filter_id", "filter_name", "category", "scope", "is_default",
    "params_json", "crop_px", "run_status", "elapsed_seconds",
) + METRIC_COLUMNS

EXTRA_BEST_FIELDS = (
    "run_id", "git_commit", "filter_id", "filter_name", "category",
    "default_status", "default_judge1_score", "default_vh_judge1_score",
    "default_rmse_pct", "default_mse_ln", "default_enl", "default_epi", "default_d_rho", "default_bias_db",
    "best_params_json", "best_scope", "best_status", "best_pass_count", "best_judge1_score", "best_vh_judge1_score",
    "best_rmse_pct", "best_mse_ln", "best_enl", "best_epi", "best_d_rho", "best_bias_db",
    "delta_rmse_pct", "delta_enl", "improvement_note",
)


def _cfg(filter_id: str, scope: str, crop_px: int = 0, **kwargs: Any) -> Tuple[str, str, int, Dict[str, Any]]:
    return (filter_id, scope, crop_px, kwargs)


def build_extra_method_configs() -> List[Tuple[str, str, int, Dict[str, Any]]]:
    """Возвращает полный список конфигураций для 10 методов без дубликатов."""
    raw_configs: List[Tuple[str, str, int, Dict[str, Any]]] = []

    # 1. TAU-P (default: radius=2, h_param=1.8)
    for r in (1, 2, 3, 4, 5, 6):
        raw_configs.append(_cfg("tau_p", "radius_sweep", radius=r, h_param=1.8))
    for h in (0.05, 0.2, 0.5, 1.0, 1.8, 3.0, 6.0, 15.0, 50.0):
        raw_configs.append(_cfg("tau_p", "h_param_sweep", radius=2, h_param=h))
    for r, h in ((3, 3.0), (4, 4.0), (5, 6.0), (3, 1.0)):
        raw_configs.append(_cfg("tau_p", "joint_corners", radius=r, h_param=h))

    # 2. PPB Gamma (default: looks=4.4, radius=2, patch_rad=1, h_param=1.5)
    for r in (1, 2, 3, 4, 5):
        raw_configs.append(_cfg("ppb_gamma", "radius_sweep", looks=4.4, radius=r, patch_rad=1, h_param=1.5))
    for pr in (0, 1, 2, 3):
        raw_configs.append(_cfg("ppb_gamma", "patch_rad_sweep", looks=4.4, radius=2, patch_rad=pr, h_param=1.5))
    for h in (0.1, 0.3, 0.75, 1.5, 3.0, 6.0, 15.0, 50.0):
        raw_configs.append(_cfg("ppb_gamma", "h_param_sweep", looks=4.4, radius=2, patch_rad=1, h_param=h))
    for lk in (0.8, 1.5, 2.5, 8.0, 16.0):
        raw_configs.append(_cfg("ppb_gamma", "looks_sweep", looks=lk, radius=2, patch_rad=1, h_param=1.5))
    for r, h, lk in ((3, 3.0, 2.0), (4, 4.0, 2.5), (3, 6.0, 4.4)):
        raw_configs.append(_cfg("ppb_gamma", "joint_corners", looks=lk, radius=r, patch_rad=1, h_param=h))

    # 3. Guided NLM (default: looks=4.4, radius=2, h_param=1.2)
    for r in (1, 2, 3, 4, 5, 6):
        raw_configs.append(_cfg("guided_nlm", "radius_sweep", looks=4.4, radius=r, h_param=1.2))
    for h in (0.05, 0.2, 0.5, 1.2, 2.5, 6.0, 15.0, 50.0):
        raw_configs.append(_cfg("guided_nlm", "h_param_sweep", looks=4.4, radius=2, h_param=h))
    for lk in (0.8, 1.5, 2.5, 8.0, 16.0):
        raw_configs.append(_cfg("guided_nlm", "looks_sweep", looks=lk, radius=2, h_param=1.2))
    for r, h, lk in ((3, 0.8, 4.4), (3, 2.5, 2.0), (4, 1.2, 2.0)):
        raw_configs.append(_cfg("guided_nlm", "joint_corners", looks=lk, radius=r, h_param=h))

    # 4. Bilateral (default: d=5, sigma_color=0.15, sigma_space=2.5)
    for d in (1, 3, 5, 9, 13, 21):
        raw_configs.append(_cfg("bilateral", "diameter_sweep", d=d, sigma_color=0.15, sigma_space=2.5))
    for sc in (0.01, 0.05, 0.15, 0.30, 0.60, 1.50):
        raw_configs.append(_cfg("bilateral", "sigma_color_sweep", d=5, sigma_color=sc, sigma_space=2.5))
    for ss in (0.5, 1.5, 2.5, 6.0, 15.0):
        raw_configs.append(_cfg("bilateral", "sigma_space_sweep", d=5, sigma_color=0.15, sigma_space=ss))
    for d, sc, ss in ((9, 0.30, 6.0), (15, 0.50, 10.0), (7, 0.08, 3.0)):
        raw_configs.append(_cfg("bilateral", "joint_corners", d=d, sigma_color=sc, sigma_space=ss))

    # 5. Wavelet Bayes (default: looks=4.4, win=5)
    for lk in (0.8, 1.2, 1.8, 2.5, 4.4, 8.0, 16.0, 32.0):
        for w in (3, 5, 11, 21):
            raw_configs.append(_cfg("wavelet_bayes", "looks_win_grid", looks=lk, win=w))

    # 6. Joint FTV-SARP (default: alpha=1.25, K=25)
    for alpha in (0.002, 0.01, 0.03, 0.08, 0.15, 0.3, 0.6, 1.25, 2.5, 6.0, 12.0):
        raw_configs.append(_cfg("joint_ftv", "alpha_sweep", alpha=alpha, K=25))
    for K in (1, 3, 8, 15, 25, 50, 100):
        raw_configs.append(_cfg("joint_ftv", "k_iter_sweep", alpha=1.25, K=K))
    for alpha, K in ((0.03, 10), (0.08, 15), (0.15, 15), (0.3, 10)):
        raw_configs.append(_cfg("joint_ftv", "stable_corners", alpha=alpha, K=K))

    # 7. MuLoG TV (default: looks=4.4, lambda_tv=0.8, n_admm=6)
    for ltv in (0.02, 0.1, 0.25, 0.5, 0.8, 1.5, 3.0, 8.0, 20.0):
        raw_configs.append(_cfg("mulog_tv", "lambda_tv_sweep", looks=4.4, lambda_tv=ltv, n_admm=6))
    for nad in (1, 2, 4, 6, 12, 20):
        raw_configs.append(_cfg("mulog_tv", "n_admm_sweep", looks=4.4, lambda_tv=0.8, n_admm=nad))
    for lk in (0.8, 2.0, 8.0):
        raw_configs.append(_cfg("mulog_tv", "looks_sweep", looks=lk, lambda_tv=0.8, n_admm=6))
    for ltv, nad, lk in ((0.25, 12, 4.4), (0.5, 12, 2.0), (1.5, 12, 2.0)):
        raw_configs.append(_cfg("mulog_tv", "joint_corners", looks=lk, lambda_tv=ltv, n_admm=nad))

    # 8. SDD-QL (default: lambda_tv=1.2, alpha=0.5, n_iter=5)
    for ltv in (0.01, 0.05, 0.15, 0.3, 0.6, 1.2, 2.5, 6.0):
        raw_configs.append(_cfg("sdd_ql", "lambda_tv_sweep", lambda_tv=ltv, alpha=0.5, n_iter=5))
    for alpha in (0.0, 0.15, 0.35, 0.5, 0.75, 1.0):
        raw_configs.append(_cfg("sdd_ql", "alpha_sweep", lambda_tv=0.3, alpha=alpha, n_iter=5))
    for ni in (1, 3, 5, 10, 20):
        raw_configs.append(_cfg("sdd_ql", "n_iter_sweep", lambda_tv=0.3, alpha=0.5, n_iter=ni))
    for ltv, alpha, ni in ((0.15, 0.2, 10), (0.08, 0.1, 10), (0.3, 0.0, 10)):
        raw_configs.append(_cfg("sdd_ql", "stable_corners", lambda_tv=ltv, alpha=alpha, n_iter=ni))

    # 9. SRAD (default: n_iter=15, dt=0.05, looks=4.4)
    for ni in (1, 5, 15, 30, 60):
        raw_configs.append(_cfg("srad", "n_iter_dt005", n_iter=ni, dt=0.05, looks=4.4))
        raw_configs.append(_cfg("srad", "n_iter_dt030", n_iter=ni, dt=0.30, looks=4.4))
    for dt in (0.01, 0.05, 0.15, 0.30, 0.60, 0.90):
        raw_configs.append(_cfg("srad", "dt_sweep", n_iter=15, dt=dt, looks=4.4))
    for lk in (0.8, 1.5, 2.5, 8.0):
        raw_configs.append(_cfg("srad", "looks_high_diff", n_iter=30, dt=0.30, looks=lk))

    # 10. SAR-Restormer V2 (default: patch_size=48, overlap=12)
    for ps in (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512):
        raw_configs.append(_cfg("restormer", "full_scene_no_overlap", patch_size=ps, overlap=0))
    for ps, ov in ((24, 6), (32, 8), (48, 12), (64, 16), (96, 24), (128, 32), (256, 32), (512, 64)):
        raw_configs.append(_cfg("restormer", "full_scene_prop_overlap", patch_size=ps, overlap=ov))
    for ov in (0, 4, 12, 24, 32, 40, 44, 47):
        raw_configs.append(_cfg("restormer", "overlap_crop_128px_p48", crop_px=128, patch_size=48, overlap=ov))

    # Дедупликация при сохранении порядка (одинаковые (filter_id, crop_px, kwargs) оставляем один раз в первом scope)
    seen = set()
    deduped: List[Tuple[str, str, int, Dict[str, Any]]] = []
    for filter_id, scope, crop_px, kw in raw_configs:
        key = (filter_id, crop_px, tuple(sorted(kw.items())))
        if key not in seen:
            seen.add(key)
            deduped.append((filter_id, scope, crop_px, kw))
    return deduped


def _params_str(kwargs: Mapping[str, Any]) -> str:
    return json.dumps(dict(sorted(kwargs.items())), ensure_ascii=False, sort_keys=True)


def _is_default_config(spec_defaults: Mapping[str, Any], kwargs: Mapping[str, Any], crop_px: int) -> bool:
    if crop_px != 0:
        return False
    return {k: v for k, v in spec_defaults.items()} == {k: v for k, v in kwargs.items()}


def _build_best_rows(run_id: str, commit: str, summary_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_filter: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in summary_rows:
        by_filter[str(row["filter_id"])].append(row)

    best_rows: List[Dict[str, Any]] = []
    for filter_id, items in sorted(by_filter.items()):
        full_scene_items = [x for x in items if int(x["crop_px"]) == 0]
        candidates = full_scene_items or items
        default_row = next((x for x in candidates if str(x["is_default"]).lower() == "true" or x["is_default"] is True), candidates[0])

        def sort_key(item: Mapping[str, Any]) -> Tuple[int, float, int, float]:
            # Ранжируем конфигурации по непрерывному скору Судьи 1 (`judge1_score_mean` in [0, 1]),
            # а не только по пороговому PASS-count, чтобы исключить искусственные скачки на границе
            # допусков и наказывать за RATIO_EXPLODE.
            status_counts = json.loads(str(item["judge1_status_counts"]))
            explode_cnt = int(status_counts.get("RATIO_EXPLODE", 0))
            pass_cnt = int(item["judge1_pass_count"])
            score = item.get("judge1_score_mean")
            score_val = float(score) if score not in (None, "") else (pass_cnt / 8.0)
            rmse = float(item["judge2_rmse_pct_mean"])
            return (1 if explode_cnt > 0 else 0, -round(score_val, 6), -pass_cnt, rmse)

        best = min(candidates, key=sort_key)
        def_rmse = float(default_row["judge2_rmse_pct_mean"])
        best_rmse = float(best["judge2_rmse_pct_mean"])
        def_enl = float(default_row["enl_mean"])
        best_enl = float(best["enl_mean"])

        def _score_of(item: Mapping[str, Any], key: str = "judge1_score_mean") -> float:
            raw_v = item.get(key)
            if raw_v not in (None, ""):
                return float(raw_v)
            if key == "judge1_score_mean":
                return float(item["judge1_pass_count"]) / max(1, int(item.get("completed_runs") or 8))
            return 0.0

        def _status_of(item: Mapping[str, Any]) -> str:
            if item.get("judge1_status"):
                return str(item["judge1_status"])
            counts = json.loads(str(item["judge1_status_counts"]))
            expanded = [str(k) for k, v in counts.items() for _ in range(int(v))]
            return str(aggregate_judge1_summary(expanded)["judge1_status"])

        def_score = _score_of(default_row, "judge1_score_mean")
        best_score = _score_of(best, "judge1_score_mean")
        def_vh_score = _score_of(default_row, "vh_judge1_score_mean")
        best_vh_score = _score_of(best, "vh_judge1_score_mean")
        def_status = _status_of(default_row)
        best_status = _status_of(best)
        note_parts = []
        if best_score > def_score + 0.01:
            note_parts.append(f"Score {def_score:.3f}->{best_score:.3f}")
        if int(best["judge1_pass_count"]) > int(default_row["judge1_pass_count"]):
            note_parts.append(f"PASS {default_row['judge1_pass_count']}->{best['judge1_pass_count']}/8")
        if best_rmse < def_rmse:
            note_parts.append(f"RMSE {best_rmse - def_rmse:+.2f}%")
        if best_enl > def_enl:
            note_parts.append(f"ENL {best_enl - def_enl:+.2f}")

        best_rows.append({
            "run_id": run_id,
            "git_commit": commit,
            "filter_id": filter_id,
            "filter_name": default_row["filter_name"],
            "category": default_row["category"],
            "default_status": def_status,
            "default_judge1_score": def_score,
            "default_vh_judge1_score": def_vh_score,
            "default_rmse_pct": def_rmse,
            "default_mse_ln": float(default_row["judge2_mse_ln_mean"]),
            "default_enl": def_enl,
            "default_epi": float(default_row["epi_mean"]),
            "default_d_rho": float(default_row["judge1_d_rho_mean"]),
            "default_bias_db": float(default_row["judge1_bias_db_mean"]),
            "best_params_json": best["params_json"],
            "best_scope": best["scope"],
            "best_status": best_status,
            "best_pass_count": int(best["judge1_pass_count"]),
            "best_judge1_score": best_score,
            "best_vh_judge1_score": best_vh_score,
            "best_rmse_pct": best_rmse,
            "best_mse_ln": float(best["judge2_mse_ln_mean"]),
            "best_enl": best_enl,
            "best_epi": float(best["epi_mean"]),
            "best_d_rho": float(best["judge1_d_rho_mean"]),
            "best_bias_db": float(best["judge1_bias_db_mean"]),
            "delta_rmse_pct": best_rmse - def_rmse,
            "delta_enl": best_enl - def_enl,
            "improvement_note": "; ".join(note_parts) if note_parts else "Базовая конфигурация оптимальна",
        })
    return best_rows


def _write_extra_summaries(output_dir: str, run_id: str, commit: str, device_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    groups = _summarize(rows, ("filter_id", "filter_name", "category", "scope", "is_default", "params_json", "crop_px"))
    for record in groups:
        record.update({"run_id": run_id, "git_commit": commit, "device": device_name})
    fields = (
        "run_id", "git_commit", "device", "filter_id", "filter_name", "category", "scope",
        "is_default", "params_json", "crop_px",
        "scene_count", "completed_runs", "skipped_runs", "judge1_status", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts",
    ) + tuple(f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("mean", "median", "std"))
    _atomic_write_csv(os.path.join(output_dir, "extra_methods_summary.csv"), groups, fields)

    best_rows = _build_best_rows(run_id, commit, groups)
    _atomic_write_csv(os.path.join(output_dir, "extra_methods_best.csv"), best_rows, EXTRA_BEST_FIELDS)


def main() -> None:
    run_id = _run_id()
    commit = _git_commit()
    device_name = str(filters_suite.device)
    if torch.cuda.is_available():
        device_name += f" ({torch.cuda.get_device_name(0)})"

    ablation_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    output_dir = os.path.join(ablation_root, f"extra_run_{run_id}")
    os.makedirs(output_dir, exist_ok=False)
    manifest_path = os.path.join(ablation_root, "latest_extra_run.json")

    configs = build_extra_method_configs()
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

    # Прогрев GPU-методов
    warm = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
    FilterRegistry.get("joint_ftv").execute(warm, warm, alpha=1.25, K=5)
    FilterRegistry.get("restormer").execute(warm, warm, patch_size=48, overlap=12, max_tiles=100000)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    rows: List[Dict[str, Any]] = []
    detail_path = os.path.join(output_dir, "extra_methods_detail.csv")
    try:
        for sc_idx, scene_id in enumerate(SCENE_IDS, 1):
            (scene_obj, vv, vh, gt, ref2, _, _, _, _, reference_season, _) = _load_season_data(scene_id, "spring")
            ref2_vh = _load_ref2_vh(scene_obj, reference_season, vv.shape)
            for filter_id, scope, crop_px, kw in configs:
                spec = FilterRegistry.get(filter_id)
                in_vv = _crop_center(vv, crop_px) if crop_px else vv
                in_vh = _crop_center(vh, crop_px) if crop_px else vh
                in_gt = _crop_center(gt, crop_px) if crop_px and gt is not None else gt
                in_ref2 = _crop_center(ref2, crop_px) if crop_px and ref2 is not None else ref2
                in_ref2_vh = _crop_center(ref2_vh, crop_px) if crop_px and ref2_vh is not None else ref2_vh

                exec_kw = dict(kw)
                if filter_id == "restormer":
                    exec_kw["max_tiles"] = 100000
                    exec_kw["batch_size"] = 256 if int(kw.get("patch_size", 48)) < 64 else 64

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
            _write_extra_summaries(output_dir, run_id, commit, device_name, rows)
            print(f"Extra ablation: сцена {sc_idx}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)

        manifest["total_rows"] = len(rows)
        manifest["status"] = "complete"
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
        _atomic_write_json(manifest_path, manifest)
        print(f"CSV extra ablation: {output_dir}; строк={len(rows)}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
        _atomic_write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
