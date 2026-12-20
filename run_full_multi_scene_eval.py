# -*- coding: utf-8 -*-
"""Сквозная оценка всех 49 фильтров SAR на всех 8 единоорбитных географических полигонах
(Беневенто, Рим, Сер-Понсон, Лес, Город, Вода, Пустыня, Эльбрус)
с использованием Системы Трех Судей (включая честный Судья 2 по VH) и классических метрик.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "код")
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from config import SCENES_REGISTRY, load_scene_rasters
from filter_registry import FilterRegistry, aggregate_judge1_summary, compute_metrics
from temporal_holdout import split_temporal_holdout
import filters_suite  # noqa: F401
import filters_proposed  # noqa: F401
import filters_literature_315  # noqa: F401

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCHEMA_VERSION = "2026-12-20-single-orbit-v2"


def _git_commit_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR, stderr=subprocess.DEVNULL
        ).decode("utf-8").strip()
    except Exception:
        return "unknown"


def _safe_mean(vals: List[float]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return float(np.mean(clean)) if clean else None


def evaluate_scene(scene_id: str, n_runs: int = 3) -> Dict[str, Dict[str, Any]]:
    sc = SCENES_REGISTRY[scene_id]
    vv, vh, bbox, gt_vv, gt_vh = load_scene_rasters(sc, "spring")
    H, W = vv.shape

    stack_names: List[str] = []
    raw_stack_vv: List[np.ndarray] = []
    raw_stack_vh: List[np.ndarray] = []
    ref2_vv: Optional[np.ndarray] = None
    ref2_vh: Optional[np.ndarray] = None

    if os.path.exists(sc.seasons_file):
        with np.load(sc.seasons_file) as s_data:
            for s in ["winter", "spring", "summer", "autumn"]:
                if f"{s}_vv" in s_data and f"{s}_vh" in s_data:
                    stack_names.append(s)
                    raw_stack_vv.append(s_data[f"{s}_vv"].astype(np.float32))
                    raw_stack_vh.append(s_data[f"{s}_vh"].astype(np.float32))

            input_seasons, reference_season = split_temporal_holdout(stack_names, "spring")
            if reference_season is not None and f"{reference_season}_vv" in s_data:
                arr_ref = s_data[f"{reference_season}_vv"].astype(np.float32)
                if arr_ref.shape != (H, W):
                    arr_ref = np.array(Image.fromarray(arr_ref).resize((W, H), Image.Resampling.BILINEAR))
                ref2_vv = arr_ref
                if f"{reference_season}_vh" in s_data:
                    arr_ref_vh = s_data[f"{reference_season}_vh"].astype(np.float32)
                    if arr_ref_vh.shape != (H, W):
                        arr_ref_vh = np.array(Image.fromarray(arr_ref_vh).resize((W, H), Image.Resampling.BILINEAR))
                    ref2_vh = arr_ref_vh
    else:
        input_seasons, reference_season = [], None

    season_indices = {name: idx for idx, name in enumerate(stack_names)}
    temporal_positions = [season_indices[name] for name in input_seasons]
    stack_vv: List[np.ndarray] = []
    stack_vh: List[np.ndarray] = []
    for s in input_seasons:
        idx = season_indices[s]
        arr_vv = raw_stack_vv[idx]
        arr_vh = raw_stack_vh[idx]
        if arr_vv.shape != (H, W):
            arr_vv = np.array(Image.fromarray(arr_vv).resize((W, H), Image.Resampling.BILINEAR))
            arr_vh = np.array(Image.fromarray(arr_vh).resize((W, H), Image.Resampling.BILINEAR))
        stack_vv.append(arr_vv)
        stack_vh.append(arr_vh)

    temporal_target_index = input_seasons.index("spring") if "spring" in input_seasons else None

    all_filters = FilterRegistry.list_all()
    scene_results: Dict[str, Dict[str, Any]] = {}

    for fid, spec in all_filters.items():
        exec_kwargs: Dict[str, Any] = {
            "temporal_stack_vv": stack_vv,
            "temporal_stack_vh": stack_vh,
            "temporal_positions": temporal_positions,
        }
        if temporal_target_index is not None:
            exec_kwargs["temporal_target_index"] = temporal_target_index

        # Прогрев
        try:
            spec.execute(vv, vh, **exec_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            print(f"  [Ошибка] Прогрев {fid} на сцене {scene_id}: {e}", flush=True)
            continue

        # Замер времени: медиана n_runs прогонов с синхронизацией CUDA
        times = []
        out_vv, out_vh = None, None
        for _ in range(max(1, int(n_runs))):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_vv, out_vh = spec.execute(vv, vh, **exec_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)

        speed_sec = float(np.median(times))
        m = compute_metrics(
            vv,
            out_vv,
            gt_lin=gt_vv,
            looks=4.4,
            ref2_lin=ref2_vv,
            raw_vh=vh,
            filt_vh=out_vh,
            ref2_vh=ref2_vh,
        )
        m["speed_sec"] = speed_sec
        m["time_ms"] = round(speed_sec * 1000.0, 2)
        m["filter_id"] = fid
        m["name"] = spec.name
        m["category"] = spec.category
        scene_results[fid] = m
        print(
            f"    [{len(scene_results):2d}/{len(all_filters)}] {fid:20s}: {speed_sec:.3f}s | "
            f"J1={m['judge1_status']:14s} (S1={m['judge1_score']:.3f}) | "
            f"J2_VV={m['judge2_rmse_pct']:5.1f}% J2_VH={m.get('vh_judge2_rmse_pct', 0.0):5.1f}%",
            flush=True,
        )

    return scene_results


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    scenes = list(SCENES_REGISTRY.keys())
    all_filters = FilterRegistry.list_all()
    n_runs = int(os.environ.get("SAR_EVAL_RUNS", "3"))
    print(f"Device: {device} | Запуск оценки всех {len(all_filters)} фильтров на {len(scenes)} сценах (n_runs={n_runs})", flush=True)
    all_scenes_data: Dict[str, Dict[str, Dict[str, Any]]] = {}

    t_start_all = time.time()
    for sc_id in scenes:
        t0 = time.time()
        print(f"\n---> Оценка сцены: {sc_id}...", flush=True)
        res = evaluate_scene(sc_id, n_runs=n_runs)
        all_scenes_data[sc_id] = res
        print(f"  Завершено {sc_id} за {time.time() - t0:.2f} с. Оценено {len(res)} фильтров.", flush=True)

    print(f"\nВсе {len(scenes)} сцен успешно рассчитаны за {time.time() - t_start_all:.2f} с.", flush=True)

    out_all_path = os.path.join(BASE_DIR, "all_scenes_eval_results.json")
    with open(out_all_path, "w", encoding="utf-8") as f:
        json.dump(all_scenes_data, f, ensure_ascii=False, indent=2)

    avg_results: Dict[str, Dict[str, Any]] = {}
    for fid, spec in all_filters.items():
        rows = [all_scenes_data[s][fid] for s in scenes if fid in all_scenes_data[s]]
        if not rows:
            continue

        statuses = [r["judge1_status"] for r in rows]
        j1_scores = [r.get("judge1_score", 0.0) for r in rows]
        vh_statuses = [r["vh_judge1_status"] for r in rows if r.get("vh_judge1_status")]
        vh_scores = [r["vh_judge1_score"] for r in rows if r.get("vh_judge1_score") is not None]
        agg_j1 = aggregate_judge1_summary(statuses, j1_scores)
        agg_vh = aggregate_judge1_summary(vh_statuses, vh_scores) if vh_statuses else None

        avg_results[fid] = {
            "filter_id": fid,
            "name": spec.name,
            "category": spec.category,
            "speed_sec": _safe_mean([r["speed_sec"] for r in rows]),
            "judge1_status": agg_j1["judge1_status"],
            "judge1_score": float(agg_j1["judge1_score"]),
            "judge1_pass_rate": float(agg_j1["judge1_pass_rate"]),
            "judge1_pass_count": int(agg_j1["judge1_pass_count"]),
            "judge2_rmse_pct": _safe_mean([r["judge2_rmse_pct"] for r in rows]),
            "judge2_mse_ln": _safe_mean([r["judge2_mse_ln"] for r in rows]),
            "judge1_bias_db": _safe_mean([r["judge1_bias_db"] for r in rows]),
            "judge1_var_ln_r": _safe_mean([r["judge1_var_ln_r"] for r in rows]),
            "judge1_psi1_target": _safe_mean([r["judge1_psi1_target"] for r in rows]),
            "judge1_rho_s_target": _safe_mean([r.get("judge1_rho_s_target") for r in rows]),
            "judge1_d_rho": _safe_mean([r["judge1_d_rho"] for r in rows]),
            "looks_est": _safe_mean([r["looks_est"] for r in rows]),
            "enl": _safe_mean([r["enl"] for r in rows]),
            "epi": _safe_mean([r["epi"] for r in rows]),
            "bias_db": _safe_mean([r["bias_db"] for r in rows]),
            "ssi": _safe_mean([r["ssi"] for r in rows]),
            "smpi": _safe_mean([r["smpi"] for r in rows]),
            "ratio_var": _safe_mean([r["ratio_var"] for r in rows]),
            "moran_i": _safe_mean([r["moran_i"] for r in rows]),
            "valid_frac": _safe_mean([r.get("valid_frac", 1.0) for r in rows]),
            "vh_judge1_status": agg_vh["judge1_status"] if agg_vh else "N/A",
            "vh_judge1_score": _safe_mean(vh_scores),
            "vh_bias_db": _safe_mean([r.get("vh_bias_db") for r in rows]),
            "vh_judge2_mse_ln": _safe_mean([r.get("vh_judge2_mse_ln") for r in rows]),
            "vh_judge2_rmse_pct": _safe_mean([r.get("vh_judge2_rmse_pct") for r in rows]),
            "psnr": _safe_mean([r.get("psnr") for r in rows]),
            "ssim": _safe_mean([r.get("ssim") for r in rows]),
        }

    out_avg_path = os.path.join(BASE_DIR, "overall_average_eval_results.json")
    with open(out_avg_path, "w", encoding="utf-8") as f:
        json.dump(avg_results, f, ensure_ascii=False, indent=2)

    prov_path = os.path.join(BASE_DIR, "eval_provenance.json")
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": SCHEMA_VERSION,
                "git_commit": _git_commit_short(),
                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                "n_scenes": len(scenes),
                "n_filters": len(avg_results),
                "n_runs": n_runs,
                "single_orbit": True,
                "rho_s_mode": "empirical_per_scene",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\nСводная таблица ({len(avg_results)} методов) сохранена в {out_avg_path}", flush=True)


if __name__ == "__main__":
    main()
