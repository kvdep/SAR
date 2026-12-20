# -*- coding: utf-8 -*-
"""Инкрементально добавляет лучшие конфигурации из глубокой абляции RABASAR
в существующий интерактивный HTML-визуализатор (`HTML Визуализация/html/data*.js` и `index.html`),
не затрагивая 49 базовых методов и не изменяя глобальный FilterRegistry.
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
import filters_literature_315 as flit
from temporal_holdout import split_temporal_holdout
from update_data_js_with_new_filters import parse_data_js
from run_rabasar_deep_ablation import build_ablation_grid, exec_cfg
from train_rabasar_dl_ablation import select_device


def pick_top_configs(summary_csv: str) -> List[Dict[str, Any]]:
    """Выбирает 6 лучших недублирующихся Парето-победителей абляции RABASAR (строго zero-leakage) для HTML."""
    with open(summary_csv, "r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    grid_by_id = {c["id"]: c for c in build_ablation_grid()}
    row_by_id = {r["config_id"]: r for r in rows}

    # Автоматический отбор по категориям с фильтром качества ENL >= 6.5 (исключает недосглаживание)
    selected_ids: List[str] = []

    def _pick(predicate, sort_key):
        cands = [
            r for r in rows
            if predicate(r) and float(r["enl"]) >= 6.5 and r["config_id"] not in selected_ids
        ]
        if cands:
            best = sorted(cands, key=sort_key)[0]
            selected_ids.append(best["config_id"])

    # 1. Лучшая zero-leakage DL-модель SAR_Ratio_RPN_ConvNeXt (8/8 PASS, макс. J1 при ENL>=6.5)
    _pick(lambda r: r["group"] == "B_new_dl", lambda r: (-float(r["judge1_score"]), -float(r["enl"])))
    # 2. Лучший классический 8/8 PASS чемпион (LOO + TAU-P)
    _pick(lambda r: r["ratio_denoiser"] == "tau_p", lambda r: (-float(r["judge1_score"]), float(r["judge2_rmse_pct"])))
    # 3. Быстрый высоко-ENL классический чемпион (LOO + SD-Nagao)
    _pick(lambda r: r["ratio_denoiser"] == "sd_nagao" and r["super_mode"] == "loo", lambda r: (-float(r["judge1_score"]), -float(r["enl"])))
    # 4. Лучший пожаро-/краесохраняющий BWAM-Joint (совместный VV+VH GLR)
    _pick(lambda r: r["super_mode"] == "bwam_joint" and r["ratio_denoiser"] == "sd_nagao", lambda r: (-float(r["judge1_score"]), float(r["dynamic_width_px"])))
    # 5. Лучший zero-leakage DL по Судье 2 (синтетический RPN без единого реального пикселя)
    _pick(lambda r: r["group"] == "A_dl_leakage" and r["leakage_free"] == "True", lambda r: (float(r["judge2_rmse_pct"]), -float(r["enl"])))
    # 6. Оригинальный ультра-резкий RuLoG-ADMM (z-Fisher Zhao 2019)
    _pick(lambda r: r["ratio_denoiser"] == "rulog_admm", lambda r: (-float(r["judge1_score"]), float(r["dynamic_width_px"])))

    result = []
    for idx, cid in enumerate(selected_ids, 1):
        cfg = dict(grid_by_id[cid])
        sr = row_by_id[cid]
        label = (
            f"42.{idx} RABASAR [{cfg['super_mode'].upper()} + {cfg['ratio_denoiser']}"
            f"{' b=' + str(cfg['blend_super']) if cfg['blend_super'] > 0 else ''}] "
            f"(J1={float(sr['judge1_score']):.3f}, J2={float(sr['judge2_rmse_pct']):.1f}%)"
        )
        cfg["html_id"] = f"rabasar_ab_{idx}_{cid.split('_')[0].lower()}"
        cfg["html_name"] = label
        cfg["summary"] = sr
        result.append(cfg)
    return result


def _encode_layers(
    vv_raw: np.ndarray,
    out_vv: np.ndarray,
    out_vh: np.ndarray,
    t_key: str,
    is_raw: bool,
    quality: int,
    max_dim: int | None,
) -> Dict[str, str]:
    """Кодирует слои SAR в WebP base64 с заданным разрешением (None = 100% нативное 1:1)."""
    vv_db = 10.0 * np.log10(np.maximum(out_vv, 1e-6))
    vh_db = 10.0 * np.log10(np.maximum(out_vh, 1e-6))
    ratio_db = vv_db - vh_db
    layers = {
        "vv": bfb.array_to_webp_base64(vv_db, -25.0, 0.0, quality=quality, max_dim=max_dim),
        "vh": bfb.array_to_webp_base64(vh_db, -32.0, -8.0, quality=quality, max_dim=max_dim),
        "ratio": bfb.array_to_webp_base64(ratio_db, 0.0, 20.0, cmap_name="viridis", quality=quality, max_dim=max_dim),
        "rgb": bfb.rgb_composite_webp_base64(vv_db, vh_db, ratio_db, quality=quality, max_dim=max_dim),
    }
    if t_key == "spring":
        res_ratio = np.ones_like(vv_raw) if is_raw else (vv_raw / np.maximum(out_vv, 1e-8))
        res_db = np.zeros_like(vv_raw) if is_raw else (10.0 * np.log10(np.maximum(res_ratio, 1e-6)))
        layers["res_ratio"] = bfb.array_to_webp_base64(res_ratio, 0.0, 2.5, cmap_name="coolwarm", quality=quality, max_dim=max_dim)
        layers["res_db"] = bfb.array_to_webp_base64(res_db, -6.0, 6.0, cmap_name="bwr", quality=quality, max_dim=max_dim)
    return layers


def main() -> None:
    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    ab_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    with open(os.path.join(ab_root, "latest_rabasar_deep_run.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    summary_csv = os.path.join(PROJECT_DIR, manifest["output_dir"], "rabasar_deep_summary.csv")
    winners = pick_top_configs(summary_csv)

    raw_max_dim = int(os.environ.get("SAR_RABASAR_HI_MAX_DIM", "0"))
    hi_max_dim = raw_max_dim if raw_max_dim > 0 else None  # None = 100% нативное разрешение сенсора
    hi_quality = int(os.environ.get("SAR_RABASAR_HI_QUALITY", "90"))
    recompute_metrics = os.environ.get("SAR_RECOMPUTE_METRICS", "0") == "1"

    print(
        f"Режим высокого разрешения для raw + 42. RABASAR-DL + 42.1..42.6: "
        f"max_dim={'NATIVE (1:1)' if hi_max_dim is None else hi_max_dim}, WebP quality={hi_quality}",
        flush=True,
    )
    for w in winners:
        print(f"  - {w['html_id']}: {w['html_name']} (source={w['id']})", flush=True)

    data_js_path = os.path.join(HTML_DIR, "data.js")
    canonical_output = os.path.join(HTML_DIR, "index.html")
    print(f"Чтение {data_js_path} (+ data_part2/3.js)...", flush=True)
    app_data = parse_data_js(data_js_path)

    seasons_order = ["spring", "summer", "autumn", "winter"]
    base_rabasar_spec = FilterRegistry.get("rabasar_dl")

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

            # 1. Исходные данные (raw) — 100% нативное разрешение
            if "raw" in s_pipe_dict:
                s_pipe_dict["raw"]["layers"] = _encode_layers(
                    vv_raw, vv_raw, vh_raw, t_key, is_raw=True, quality=hi_quality, max_dim=hi_max_dim
                )

            # 2. Базовый метод 42 (rabasar_dl) — 100% нативное разрешение (метрики сохраняются)
            if "rabasar_dl" in s_pipe_dict and base_rabasar_spec is not None:
                base_vv, base_vh = base_rabasar_spec.execute(
                    vv_raw,
                    vh_raw,
                    temporal_stack_vv=cur_st_vv,
                    temporal_stack_vh=cur_st_vh,
                    temporal_target_index=t_idx,
                    temporal_positions=t_pos,
                )
                s_pipe_dict["rabasar_dl"]["layers"] = _encode_layers(
                    vv_raw, base_vv, base_vh, t_key, is_raw=False, quality=hi_quality, max_dim=hi_max_dim
                )

            # 3. Все 6 лучших абляций RABASAR (42.1–42.6) — 100% нативное разрешение
            for wcfg in winners:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0_e = time.perf_counter()
                out_vv, out_vh = exec_cfg(wcfg, vv_raw, vh_raw, cur_st_vv, cur_st_vh, t_idx, t_pos, sc_id, dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                exec_ms = (time.perf_counter() - t0_e) * 1000.0

                existing_entry = s_pipe_dict.get(wcfg["html_id"])
                if existing_entry and isinstance(existing_entry.get("metrics"), dict) and not recompute_metrics:
                    m = existing_entry["metrics"]
                else:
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
        print(
            f"[HTML HI-RES] Сцена {sc_id} {scene_shape} обновлена ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    # Сохраняем бандл, добавив метаданные новых RABASAR-абляций в FILTER_METADATA
    extra_meta = []
    for wcfg in winners:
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

    orig_get_meta = FilterRegistry.get_metadata
    FilterRegistry.get_metadata = classmethod(lambda cls: list(orig_get_meta()) + extra_meta)
    try:
        bfb._save_bundle(app_data, canonical_output, data_js_path)
    finally:
        FilterRegistry.get_metadata = orig_get_meta

    for fname in ("data.js", "data_part2.js", "data_part3.js", "index.html"):
        fpath = os.path.join(HTML_DIR, fname)
        if os.path.exists(fpath):
            mb = os.path.getsize(fpath) / (1024.0 * 1024.0)
            print(f"  [BUNDLE] {fname}: {mb:.1f} MiB", flush=True)
    print(f"[OK] Обновлены {canonical_output} и data*.js в нативном 1:1 разрешении (WebP q={hi_quality}).", flush=True)


if __name__ == "__main__":
    main()
