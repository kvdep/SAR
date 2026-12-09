# -*- coding: utf-8 -*-
"""Сквозная оценка всех фильтров SAR на всех 8 географических полигонах
(Беневенто, Рим, Сер-Понсон, Лес, Город, Вода, Пустыня, Эльбрус)
с использованием Системы Трех Судей и классических метрик.
"""

from __future__ import annotations

import os
import sys
import time
import json
import numpy as np
from PIL import Image
import torch

MODULE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "HTML Визуализация", "код")
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from config import SCENES_REGISTRY, load_scene_rasters
from filter_registry import FilterRegistry, aggregate_judge1_summary, compute_metrics
from temporal_holdout import split_temporal_holdout
import filters_suite
import filters_proposed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

def evaluate_scene(scene_id: str):
    sc = SCENES_REGISTRY[scene_id]
    vv, vh, bbox, gt_vv, gt_vh = load_scene_rasters(sc, "spring")
    H, W = vv.shape
    
    s_data = np.load(sc.seasons_file) if os.path.exists(sc.seasons_file) else None
    stack_names = []
    raw_stack_vv = []
    raw_stack_vh = []
    if s_data is not None:
        for s in ["winter", "spring", "summer", "autumn"]:
            if f"{s}_vv" in s_data and f"{s}_vh" in s_data:
                stack_names.append(s)
                raw_stack_vv.append(s_data[f"{s}_vv"].astype(np.float32))
                raw_stack_vh.append(s_data[f"{s}_vh"].astype(np.float32))

    input_seasons, reference_season = split_temporal_holdout(stack_names, "spring")
    season_indices = {name: idx for idx, name in enumerate(stack_names)}
    temporal_positions = [season_indices[name] for name in input_seasons]
    stack_vv = []
    stack_vh = []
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
    ref2_vv = None
    ref2_vh = None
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

    all_filters = FilterRegistry.list_all()
    scene_results = {}

    for fid, spec in all_filters.items():
        # Передаём temporal_target_index всем многовременным фильтрам (quegan_yu, tau_v, rabasar_dl, каскадам),
        # чтобы исключить повторный учёт целевого кадра внутри стека и сохранить привязку дат.
        exec_kwargs = {
            "temporal_stack_vv": stack_vv,
            "temporal_stack_vh": stack_vh,
        }
        if temporal_target_index is not None:
            exec_kwargs["temporal_target_index"] = temporal_target_index
        if fid == "quegan_yu" or fid == "rabasar_dl":
            exec_kwargs["temporal_positions"] = temporal_positions

        # Прогрев
        try:
            spec.execute(vv, vh, **exec_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            print(f"  [Ошибка] Прогрев {fid} на сцене {scene_id}: {e}")
            continue

        # Замер времени: 3 прогона с CUDA синхронизацией
        times = []
        n_runs = 3
        out_vv, out_vh = None, None
        for _ in range(n_runs):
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
            vv, out_vv, gt_lin=gt_vv, looks=4.4, ref2_lin=ref2_vv,
            raw_vh=vh, filt_vh=out_vh, ref2_vh=ref2_vh,
        )
        m["speed_sec"] = speed_sec
        m["filter_id"] = fid
        m["name"] = spec.name
        m["category"] = spec.category
        scene_results[fid] = m
        print(f"    [{len(scene_results)}/{len(all_filters)}] {fid}: {speed_sec:.3f}с, статус={m['judge1_status']}", flush=True)

    return scene_results

def main():
    scenes = list(SCENES_REGISTRY.keys())
    all_filters = FilterRegistry.list_all()
    print(f"Запуск оценки всех {len(all_filters)} фильтров на {len(scenes)} сценах: {scenes}")
    all_scenes_data = {}
    
    t_start_all = time.time()
    for sc_id in scenes:
        t0 = time.time()
        print(f"\n---> Оценка сцены: {sc_id}...")
        res = evaluate_scene(sc_id)
        all_scenes_data[sc_id] = res
        print(f"  Завершено {sc_id} за {time.time() - t0:.2f} с. Оценено {len(res)} фильтров.")

    print(f"\nВсе 8 сцен успешно рассчитаны за {time.time() - t_start_all:.2f} с.")

    # Сохраняем подробный JSON со всеми сценами
    with open("all_scenes_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(all_scenes_data, f, ensure_ascii=False, indent=2)

    # Вычисляем усредненные показатели по всем сценам
    avg_results = {}
    all_filters = FilterRegistry.list_all()
    for fid, spec in all_filters.items():
        speeds = [all_scenes_data[s][fid]["speed_sec"] for s in scenes if fid in all_scenes_data[s]]
        j2_rmse = [all_scenes_data[s][fid]["judge2_rmse_pct"] for s in scenes if fid in all_scenes_data[s]]
        j2_mse = [all_scenes_data[s][fid]["judge2_mse_ln"] for s in scenes if fid in all_scenes_data[s]]
        j1_bias = [all_scenes_data[s][fid]["judge1_bias_db"] for s in scenes if fid in all_scenes_data[s]]
        j1_var_ln = [all_scenes_data[s][fid]["judge1_var_ln_r"] for s in scenes if fid in all_scenes_data[s]]
        j1_psi1 = [all_scenes_data[s][fid]["judge1_psi1_target"] for s in scenes if fid in all_scenes_data[s]]
        j1_d_rho = [all_scenes_data[s][fid]["judge1_d_rho"] for s in scenes if fid in all_scenes_data[s]]
        looks = [all_scenes_data[s][fid]["looks_est"] for s in scenes if fid in all_scenes_data[s]]
        enls = [all_scenes_data[s][fid]["enl"] for s in scenes if fid in all_scenes_data[s]]
        epis = [all_scenes_data[s][fid]["epi"] for s in scenes if fid in all_scenes_data[s]]
        biases = [all_scenes_data[s][fid]["bias_db"] for s in scenes if fid in all_scenes_data[s]]
        ssis = [all_scenes_data[s][fid]["ssi"] for s in scenes if fid in all_scenes_data[s]]
        smpis = [all_scenes_data[s][fid]["smpi"] for s in scenes if fid in all_scenes_data[s]]
        r_vars = [all_scenes_data[s][fid]["ratio_var"] for s in scenes if fid in all_scenes_data[s]]
        morans = [all_scenes_data[s][fid]["moran_i"] for s in scenes if fid in all_scenes_data[s]]
        
        # Метрики относительно внешнего GT (вычисляются только при наличии переданного I_gt; на реальных Sentinel-1 vv_gt/vh_gt нет)
        psnrs = [
            all_scenes_data[s][fid]["psnr"]
            for s in scenes
            if fid in all_scenes_data[s] and all_scenes_data[s][fid].get("psnr") is not None
        ]
        ssims = [
            all_scenes_data[s][fid]["ssim"]
            for s in scenes
            if fid in all_scenes_data[s] and all_scenes_data[s][fid].get("ssim") is not None
        ]

        # Агрегация Судьи 1 без произвольного разрешения ничьих: непрерывный скор + доля PASS + честная мода / MIXED.
        statuses = [all_scenes_data[s][fid]["judge1_status"] for s in scenes if fid in all_scenes_data[s]]
        j1_scores = [all_scenes_data[s][fid].get("judge1_score", 0.0) for s in scenes if fid in all_scenes_data[s]]
        vh_statuses = [all_scenes_data[s][fid]["vh_judge1_status"] for s in scenes if fid in all_scenes_data[s] and all_scenes_data[s][fid].get("vh_judge1_status")]
        vh_scores = [all_scenes_data[s][fid]["vh_judge1_score"] for s in scenes if fid in all_scenes_data[s] and all_scenes_data[s][fid].get("vh_judge1_score") is not None]
        vh_biases = [all_scenes_data[s][fid]["vh_bias_db"] for s in scenes if fid in all_scenes_data[s] and all_scenes_data[s][fid].get("vh_bias_db") is not None]
        valid_fracs = [all_scenes_data[s][fid].get("valid_frac", 1.0) for s in scenes if fid in all_scenes_data[s]]
        agg_j1 = aggregate_judge1_summary(statuses, j1_scores)
        agg_vh = aggregate_judge1_summary(vh_statuses, vh_scores) if vh_statuses else None

        avg_results[fid] = {
            "filter_id": fid,
            "name": spec.name,
            "category": spec.category,
            "speed_sec": float(np.mean(speeds)),
            "judge1_status": agg_j1["judge1_status"],
            "judge1_score": float(agg_j1["judge1_score"]),
            "judge1_pass_rate": float(agg_j1["judge1_pass_rate"]),
            "judge1_pass_count": int(agg_j1["judge1_pass_count"]),
            "judge2_rmse_pct": float(np.mean(j2_rmse)),
            "judge2_mse_ln": float(np.mean(j2_mse)),
            "judge1_bias_db": float(np.mean(j1_bias)),
            "judge1_var_ln_r": float(np.mean(j1_var_ln)),
            "judge1_psi1_target": float(np.mean(j1_psi1)),
            "judge1_d_rho": float(np.mean(j1_d_rho)),
            "looks_est": float(np.mean(looks)),
            "enl": float(np.mean(enls)),
            "epi": float(np.mean(epis)),
            "bias_db": float(np.mean(biases)),
            "ssi": float(np.mean(ssis)),
            "smpi": float(np.mean(smpis)),
            "ratio_var": float(np.mean(r_vars)),
            "moran_i": float(np.mean(morans)),
            "valid_frac": float(np.mean(valid_fracs)) if valid_fracs else None,
            "vh_judge1_status": agg_vh["judge1_status"] if agg_vh else "N/A",
            "vh_judge1_score": float(np.mean(vh_scores)) if vh_scores else None,
            "vh_bias_db": float(np.mean(vh_biases)) if vh_biases else None,
            "psnr": float(np.mean(psnrs)) if psnrs else None,
            "ssim": float(np.mean(ssims)) if ssims else None,
        }

    with open("overall_average_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(avg_results, f, ensure_ascii=False, indent=2)

    print("\nСводная таблица усредненных результатов сохранена в overall_average_eval_results.json")

if __name__ == "__main__":
    main()
