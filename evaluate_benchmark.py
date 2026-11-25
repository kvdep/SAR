# -*- coding: utf-8 -*-
"""Полный запуск валидации всех 32 методов фильтрации SAR
с использованием системы контроля качества (Три Судьи + Классика).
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
from filter_registry import FilterRegistry, compute_metrics
import filters_suite
import filters_proposed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

def evaluate_scene(scene_id: str):
    sc = SCENES_REGISTRY[scene_id]
    vv, vh, bbox, gt_vv, gt_vh = load_scene_rasters(sc, "spring")
    H, W = vv.shape
    
    s_data = np.load(sc.seasons_file) if os.path.exists(sc.seasons_file) else None
    stack_vv = []
    stack_vh = []
    ref2_vv = None
    if s_data is not None:
        for s in ["winter", "spring", "summer", "autumn"]:
            if f"{s}_vv" in s_data:
                arr_vv = s_data[f"{s}_vv"].astype(np.float32)
                arr_vh = s_data[f"{s}_vh"].astype(np.float32)
                if arr_vv.shape != (H, W):
                    arr_vv = np.array(Image.fromarray(arr_vv).resize((W, H), Image.Resampling.BILINEAR))
                    arr_vh = np.array(Image.fromarray(arr_vh).resize((W, H), Image.Resampling.BILINEAR))
                stack_vv.append(arr_vv)
                stack_vh.append(arr_vh)
        for s in ["summer", "autumn", "winter"]:
            if f"{s}_vv" in s_data:
                arr_ref = s_data[f"{s}_vv"].astype(np.float32)
                if arr_ref.shape != (H, W):
                    arr_ref = np.array(Image.fromarray(arr_ref).resize((W, H), Image.Resampling.BILINEAR))
                ref2_vv = arr_ref
                break

    all_filters = FilterRegistry.list_all()
    scene_results = {}

    for fid, spec in all_filters.items():
        # Замер времени выполнения (с синхронизацией CUDA)
        try:
            spec.execute(vv, vh, temporal_stack_vv=stack_vv, temporal_stack_vh=stack_vh)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            print(f"Error warmup {fid}: {e}")
            continue

        times = []
        n_runs = 3
        out_vv, out_vh = None, None
        for _ in range(n_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out_vv, out_vh = spec.execute(vv, vh, temporal_stack_vv=stack_vv, temporal_stack_vh=stack_vh)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)

        speed_sec = float(np.median(times))
        m = compute_metrics(vv, out_vv, gt_lin=gt_vv, looks=4.4, ref2_lin=ref2_vv)
        m["speed_sec"] = speed_sec
        m["filter_id"] = fid
        m["name"] = spec.name
        m["category"] = spec.category
        scene_results[fid] = m
        print(f"[{fid:25s}] speed={speed_sec:.4f}s | J1={m['judge1_status']:14s} | J2 RMSE={m['judge2_rmse_pct']:5.2f}% | MSE_ln={m['judge2_mse_ln']:.4f} | ENL={m['enl']:6.2f} | EPI={m['epi']:.3f}")

    return scene_results

if __name__ == "__main__":
    print("Evaluating Benevento benchmark (all 32 filters)...")
    ben_res = evaluate_scene("benevento")
    print(f"\nCompleted Benevento. Total filters evaluated: {len(ben_res)}")
    with open("benevento_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(ben_res, f, ensure_ascii=False, indent=2)
