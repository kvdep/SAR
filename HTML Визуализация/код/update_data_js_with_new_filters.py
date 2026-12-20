# -*- coding: utf-8 -*-
"""Инкрементально добавляет или обновляет слои и метрики для новых фильтров
в существующем HTML Визуализация/html/data.js (~45 сек вместо пересборки всех 49 фильтров).
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import build_full_benchmark as bfb
from config import SCENES_REGISTRY, HTML_DIR, load_scene_rasters
from filter_registry import FilterRegistry, compute_metrics
from temporal_holdout import split_temporal_holdout


TARGET_IDS = (
    "sd_nagao",
    "gli_rtde",
    "aitv_sar",
    "cf_nls_yj",
    "gr2r_gamma",
    "rpn_trigamma",
    "rabasar_dl",
)


def parse_data_js(data_js_path: str) -> Dict[str, Any]:
    dec = json.JSONDecoder()
    app_data: Dict[str, Any] = {}
    out_dir = os.path.dirname(data_js_path)
    for fname, marker in (
        (os.path.basename(data_js_path), "window.DATA = "),
        ("data_part2.js", "Object.assign(window.DATA, "),
        ("data_part3.js", "Object.assign(window.DATA, "),
        ("data_part4.js", "Object.assign(window.DATA, "),
        ("data_part5.js", "Object.assign(window.DATA, "),
    ):
        fpath = os.path.join(out_dir, fname)
        if not os.path.isfile(fpath):
            continue
        with open(fpath, "r", encoding="utf-8") as handle:
            raw = handle.read()
        start = raw.find(marker)
        if start == -1:
            continue
        chunk, _ = dec.raw_decode(raw, start + len(marker))
        if isinstance(chunk, dict):
            app_data.update(chunk)
    if not app_data:
        raise RuntimeError(f"Не найдены данные DATA в {data_js_path}")
    return app_data


def main() -> None:
    data_js_path = os.path.join(HTML_DIR, "data.js")
    canonical_output = os.path.join(HTML_DIR, "index.html")
    print(f"Чтение {data_js_path}...", flush=True)
    app_data = parse_data_js(data_js_path)

    gis_max_dim = int(os.environ.get("SAR_GIS_MAX_DIM", "720"))
    gis_quality = int(os.environ.get("SAR_GIS_QUALITY", "52"))
    seasons_order = ["spring", "summer", "autumn", "winter"]
    all_filters = FilterRegistry.list_all()

    t0 = time.perf_counter()
    for sc_id, sc in SCENES_REGISTRY.items():
        if sc_id not in app_data:
            continue
        sc_obj = app_data[sc_id]
        seasons_dict = sc_obj.get("seasons", {})
        s_data = np.load(sc.seasons_file) if os.path.exists(sc.seasons_file) else None

        stack_names, stack_vv_raw, stack_vh_raw = [], [], []
        if s_data is not None:
            for s in ("winter", "spring", "summer", "autumn"):
                if f"{s}_vv" in s_data and f"{s}_vh" in s_data:
                    stack_names.append(s)
                    stack_vv_raw.append(s_data[f"{s}_vv"].astype(np.float32))
                    stack_vh_raw.append(s_data[f"{s}_vh"].astype(np.float32))

        for t_key in seasons_order:
            if t_key not in seasons_dict:
                continue
            s_pipe_dict = seasons_dict[t_key]
            vv_raw, vh_raw, _, vv_gt, _ = load_scene_rasters(sc, t_key)
            has_gt = vv_gt is not None
            H_curr, W_curr = vv_raw.shape

            input_seasons, reference_season = split_temporal_holdout(stack_names, t_key)
            season_indices = {name: idx for idx, name in enumerate(stack_names)}
            cur_stack_vv, cur_stack_vh = [], []
            for s in input_seasons:
                idx = season_indices[s]
                av, ah = stack_vv_raw[idx], stack_vh_raw[idx]
                if av.shape != (H_curr, W_curr):
                    av = np.array(Image.fromarray(av).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                    ah = np.array(Image.fromarray(ah).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                cur_stack_vv.append(av)
                cur_stack_vh.append(ah)
            temporal_target_index = input_seasons.index(t_key) if t_key in input_seasons else None
            ref2_vv = None
            if reference_season is not None and s_data is not None and f"{reference_season}_vv" in s_data:
                ref2_vv = s_data[f"{reference_season}_vv"].astype(np.float32)
                if ref2_vv.shape != (H_curr, W_curr):
                    ref2_vv = np.array(Image.fromarray(ref2_vv).resize((W_curr, H_curr), Image.Resampling.BILINEAR))

            for p_id in TARGET_IDS:
                spec = all_filters[p_id]
                t0_exec = time.perf_counter()
                fkw: Dict[str, Any] = {
                    "temporal_stack_vv": cur_stack_vv,
                    "temporal_stack_vh": cur_stack_vh,
                }
                if p_id == "rabasar_dl" and temporal_target_index is not None:
                    fkw["temporal_target_index"] = temporal_target_index
                out_vv, out_vh = spec.execute(vv_raw, vh_raw, **fkw)
                if spec.is_gpu and torch.cuda.is_available():
                    torch.cuda.synchronize()
                exec_ms = (time.perf_counter() - t0_exec) * 1000.0

                vv_db = 10.0 * np.log10(np.maximum(out_vv, 1e-6))
                vh_db = 10.0 * np.log10(np.maximum(out_vh, 1e-6))
                ratio_db = vv_db - vh_db
                m = compute_metrics(
                    vv_raw, out_vv,
                    gt_lin=(vv_gt if (t_key == "spring" and has_gt) else None),
                    looks=4.4,
                    ref2_lin=ref2_vv,
                )
                m["time_ms"] = round(exec_ms, 2)

                layers = {
                    "vv": bfb.array_to_webp_base64(vv_db, -25.0, 0.0, quality=gis_quality, max_dim=gis_max_dim),
                    "vh": bfb.array_to_webp_base64(vh_db, -32.0, -8.0, quality=gis_quality, max_dim=gis_max_dim),
                    "ratio": bfb.array_to_webp_base64(ratio_db, 0.0, 20.0, cmap_name="viridis", quality=gis_quality, max_dim=gis_max_dim),
                    "rgb": bfb.rgb_composite_webp_base64(vv_db, vh_db, ratio_db, quality=gis_quality, max_dim=gis_max_dim),
                }
                if t_key == "spring":
                    res_ratio = vv_raw / np.maximum(out_vv, 1e-8)
                    res_db = 10.0 * np.log10(np.maximum(res_ratio, 1e-6))
                    layers["res_ratio"] = bfb.array_to_webp_base64(res_ratio, 0.0, 2.5, cmap_name="coolwarm", quality=gis_quality, max_dim=gis_max_dim)
                    layers["res_db"] = bfb.array_to_webp_base64(res_db, -6.0, 6.0, cmap_name="bwr", quality=gis_quality, max_dim=gis_max_dim)

                s_pipe_dict[p_id] = {"name": spec.name, "metrics": m, "layers": layers}

        if "spring" in seasons_dict:
            sc_obj["pipelines"] = seasons_dict["spring"]
        print(f"[data.js +7] Сцена {sc_id} обновлена ({time.perf_counter() - t0:.1f}s)", flush=True)

    bfb._save_bundle(app_data, canonical_output, data_js_path)
    sz_mib = os.path.getsize(data_js_path) / (1024 * 1024)
    print(f"[OK] data.js ({sz_mib:.2f} MiB) и index.html обновлены для {len(all_filters)} фильтров.", flush=True)


if __name__ == "__main__":
    main()
