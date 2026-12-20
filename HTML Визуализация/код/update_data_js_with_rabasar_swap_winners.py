# -*- coding: utf-8 -*-
"""Инкрементально добавляет 6 лучших НОВЫХ чемпионов замены денойзера RABASAR (42.7–42.12)
в интерактивный HTML-визуализатор (`index.html` + `data.js`..`data_part5.js`) в 100% нативном 1:1 разрешении (WebP q=90),
полностью сохраняя все 49 базовых фильтров и 6 существующих слоёв `42.1`–`42.6`.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP_DIR = os.path.join(HERE, "experiments")
for p in (PROJECT_DIR, HERE, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_full_benchmark as bfb
from config import HTML_DIR, SCENES_REGISTRY, load_scene_rasters
from filter_registry import FilterRegistry, compute_metrics
import filters_suite
import filters_proposed
import filters_literature_315 as flit
from temporal_holdout import split_temporal_holdout
from update_data_js_with_new_filters import parse_data_js
from update_data_js_with_rabasar_ablations import _encode_layers, pick_top_configs
from run_rabasar_denoiser_swap_ablation import build_stage1_grid, exec_swap_cfg
from train_rabasar_dl_ablation import select_device


def pick_swap_winners(manifest: Dict[str, Any], s1_csv: str, s2_csv: str) -> List[Dict[str, Any]]:
    """6 лучших недублирующихся zero-leakage чемпионов замены денойзера (по одному из каждого семейства)."""
    with open(s1_csv, "r", encoding="utf-8-sig") as f:
        s1_rows = list(csv.DictReader(f))
    with open(s2_csv, "r", encoding="utf-8-sig") as f:
        s2_rows = list(csv.DictReader(f))
    row_by_id = {r["config_id"]: r for r in (s1_rows + s2_rows)}
    cfg_by_id = {c["id"]: c for c in (build_stage1_grid() + manifest.get("stage2_grid", []))}

    target_specs = [
        ("rabasar_ab_7_jftv", "42.7", "S1_loo_joint_ftv"),
        ("rabasar_ab_8_lnlm", "42.8", "S1_am_log_nlm"),
        ("rabasar_ab_9_cfnl", "42.9", "S1_am_cf_nls_yj"),
        ("rabasar_ab_10_jlee", "42.10", "S1_am_j_inv_lee"),
        ("rabasar_ab_11_lwav", "42.11", "S1_loo_log_wavelet_bayes"),
        ("rabasar_ab_12_gr2r", "42.12", "S1_loo_gr2r_gamma"),
    ]
    out: List[Dict[str, Any]] = []
    for html_id, num_prefix, cid in target_specs:
        cfg = dict(cfg_by_id[cid])
        sr = row_by_id[cid]
        label = (
            f"{num_prefix} RABASAR [{cfg['super_mode'].upper()} + {cfg['tag']}] "
            f"(J1={float(sr['judge1_score']):.3f}, ENL={float(sr['enl']):.1f}, Wdy={float(sr['dynamic_width_px']):.1f}px)"
        )
        cfg["html_id"] = html_id
        cfg["html_name"] = label
        cfg["summary"] = sr
        out.append(cfg)
    return out


def main() -> None:
    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    ab_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    with open(os.path.join(ab_root, "latest_rabasar_swap_run.json"), "r", encoding="utf-8") as f:
        swap_manifest = json.load(f)
    swap_dir = os.path.join(PROJECT_DIR, swap_manifest["output_dir"])
    swap_winners = pick_swap_winners(
        swap_manifest,
        os.path.join(swap_dir, "rabasar_swap_stage1_summary.csv"),
        os.path.join(swap_dir, "rabasar_swap_stage2_tuning.csv"),
    )

    # Сохраняем метаданные 42.1–42.6 из предыдущего прогона
    with open(os.path.join(ab_root, "latest_rabasar_deep_run.json"), "r", encoding="utf-8") as f:
        deep_manifest = json.load(f)
    deep_winners = pick_top_configs(os.path.join(PROJECT_DIR, deep_manifest["output_dir"], "rabasar_deep_summary.csv"))

    raw_max_dim = int(os.environ.get("SAR_RABASAR_HI_MAX_DIM", "0"))
    hi_max_dim = raw_max_dim if raw_max_dim > 0 else None
    hi_quality = int(os.environ.get("SAR_RABASAR_HI_QUALITY", "90"))

    print(
        f"Добавление 6 новых чемпионов замены денойзера (42.7–42.12) в нативном 1:1 разрешении (WebP q={hi_quality}):",
        flush=True,
    )
    for w in swap_winners:
        print(f"  - {w['html_id']}: {w['html_name']} (source={w['id']})", flush=True)

    data_js_path = os.path.join(HTML_DIR, "data.js")
    canonical_output = os.path.join(HTML_DIR, "index.html")
    print(f"Чтение {data_js_path} (+ data_part*.js)...", flush=True)
    app_data = parse_data_js(data_js_path)

    seasons_order = ["spring", "summer", "autumn", "winter"]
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

        scene_shape = None
        for t_key in seasons_order:
            if t_key not in seasons_dict:
                continue
            s_pipe_dict = seasons_dict[t_key]
            vv_raw, vh_raw, _, _, _ = load_scene_rasters(sc, t_key)
            H_curr, W_curr = vv_raw.shape
            scene_shape = (H_curr, W_curr)

            input_seasons, reference_season = split_temporal_holdout(stack_names, t_key)
            season_indices = {name: idx for idx, name in enumerate(stack_names)}
            cur_st_vv, cur_st_vh = [], []
            for s in input_seasons:
                idx = season_indices[s]
                av, ah = stack_vv_raw[idx], stack_vh_raw[idx]
                if av.shape != (H_curr, W_curr):
                    av = np.array(Image.fromarray(av).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                    ah = np.array(Image.fromarray(ah).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                cur_st_vv.append(av)
                cur_st_vh.append(ah)
            t_idx = input_seasons.index(t_key) if t_key in input_seasons else 0
            t_pos = [season_indices[s] for s in input_seasons]

            ref2_vv, ref2_vh = None, None
            if reference_season is not None and s_data is not None:
                if f"{reference_season}_vv" in s_data:
                    ref2_vv = s_data[f"{reference_season}_vv"].astype(np.float32)
                    if ref2_vv.shape != (H_curr, W_curr):
                        ref2_vv = np.array(Image.fromarray(ref2_vv).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                if f"{reference_season}_vh" in s_data:
                    ref2_vh = s_data[f"{reference_season}_vh"].astype(np.float32)
                    if ref2_vh.shape != (H_curr, W_curr):
                        ref2_vh = np.array(Image.fromarray(ref2_vh).resize((W_curr, H_curr), Image.Resampling.BILINEAR))

            for wcfg in swap_winners:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0_e = time.perf_counter()
                out_vv, out_vh = exec_swap_cfg(wcfg, vv_raw, vh_raw, cur_st_vv, cur_st_vh, t_idx, t_pos, sc_id, dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                exec_ms = (time.perf_counter() - t0_e) * 1000.0

                m = compute_metrics(
                    vv_raw, out_vv, gt_lin=None, looks=4.4,
                    ref2_lin=ref2_vv, raw_vh=vh_raw, filt_vh=out_vh, ref2_vh=ref2_vh,
                )
                m["time_ms"] = round(exec_ms, 2)
                layers = _encode_layers(
                    vv_raw, out_vv, out_vh, t_key, is_raw=False, quality=hi_quality, max_dim=hi_max_dim
                )
                s_pipe_dict[wcfg["html_id"]] = {"name": wcfg["html_name"], "metrics": m, "layers": layers}

        if "spring" in seasons_dict:
            sc_obj["pipelines"] = seasons_dict["spring"]
        print(f"[HTML +SWAP] Сцена {sc_id} {scene_shape} обновлена ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Полный список метаданных: 49 базовых + 42.1..42.6 + 42.7..42.12
    extra_meta = []
    for wcfg in deep_winners:
        extra_meta.append({
            "id": wcfg["html_id"],
            "name": wcfg["html_name"],
            "category": "multitemp",
            "default_kwargs": {
                "super_mode": wcfg["super_mode"],
                "blend_super": wcfg["blend_super"],
                "ratio_denoiser": wcfg["ratio_denoiser"],
            },
            "is_gpu": wcfg["ratio_denoiser"] in ("rpn_trigamma", "ratio_rpn_v2", "sd_nagao"),
            "description": f"Победитель глубокой абляции RABASAR ({wcfg['id']}; zero-leakage={wcfg['leakage_free']}; native 1:1 WebP q={hi_quality}).",
            "last_modified": "2026-12-12",
        })
    for wcfg in swap_winners:
        extra_meta.append({
            "id": wcfg["html_id"],
            "name": wcfg["html_name"],
            "category": "multitemp",
            "default_kwargs": {
                "super_mode": wcfg["super_mode"],
                "blend_super": 0.0,
                "ratio_denoiser": wcfg["denoiser"],
            },
            "is_gpu": wcfg["denoiser"] in ("gr2r_gamma", "cf_nls_yj", "joint_ftv"),
            "description": f"Победитель абляции замены денойзера RABASAR ({wcfg['id']}; семейство {wcfg['family']}; zero-leakage=True; native 1:1 WebP q={hi_quality}).",
            "last_modified": "2026-12-16",
        })

    orig_get_meta = FilterRegistry.get_metadata
    FilterRegistry.get_metadata = classmethod(lambda cls: list(orig_get_meta()) + extra_meta)
    try:
        bfb._save_bundle(app_data, canonical_output, data_js_path)
    finally:
        FilterRegistry.get_metadata = orig_get_meta

    for fname in ("data.js", "data_part2.js", "data_part3.js", "data_part4.js", "data_part5.js", "index.html"):
        fpath = os.path.join(HTML_DIR, fname)
        if os.path.exists(fpath):
            mb = os.path.getsize(fpath) / (1024.0 * 1024.0)
            print(f"  [BUNDLE] {fname}: {mb:.1f} MiB", flush=True)
    print(f"[OK] Обновлены {canonical_output} и data*.js (5 частей) с 6 новыми чемпионами 42.7–42.12.", flush=True)


if __name__ == "__main__":
    main()
