# -*- coding: utf-8 -*-
"""Генерирует визуальные сравнения кропов (резкость границ + очаг гари) для метода 42 RABASAR.

Соблюдает правила визуализации:
- контрастная обводка текста (patheffects.withStroke),
- крупный читаемый тезисный текст поверх графиков без перекрытий.
"""

from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
PROJECT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))
for p in (PROJECT_DIR, CODE_DIR, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import SCENES_REGISTRY, load_scene_rasters
import filters_suite
import filters_literature_315 as flit
from temporal_holdout import split_temporal_holdout
from run_rabasar_deep_ablation import build_ablation_grid, exec_cfg
from update_data_js_with_rabasar_ablations import pick_top_configs
from train_rabasar_dl_ablation import select_device


def to_db_norm(arr: np.ndarray, vmin: float = -22.0, vmax: float = 0.0) -> np.ndarray:
    db = 10.0 * np.log10(np.maximum(arr.astype(np.float32), 1e-6))
    return np.clip((db - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)


def main() -> None:
    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    ab_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    with open(os.path.join(ab_root, "latest_rabasar_deep_run.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    run_dir = os.path.join(PROJECT_DIR, manifest["output_dir"])
    summary_csv = os.path.join(run_dir, "rabasar_deep_summary.csv")

    grid_by_id = {c["id"]: c for c in build_ablation_grid()}
    winners = pick_top_configs(summary_csv)

    # Формируем 6 панелей: Raw, текущий RABASAR (b=0.25), текущий RABASAR (b=0.0), + 3 лучших победителя
    panels_cfg = [
        ("RAW", None),
        ("42. Base (b=0.25)", grid_by_id["A01_base_rpn_old_b025"]),
        ("42. Base (b=0.0)", grid_by_id["A02_base_rpn_old_b000"]),
    ]
    for w in winners[:3]:
        short_lbl = f"{w['super_mode'].upper()}+{w['ratio_denoiser']}"
        panels_cfg.append((short_lbl, w))

    # 1. Кроп 220x220 на city (чёткая застройка, река, магистраль) и forest (с очагом гари)
    fig, axes = plt.subplots(2, len(panels_cfg), figsize=(3.6 * len(panels_cfg), 7.6), dpi=160)
    fig.patch.set_facecolor("#111318")
    stroke_dark = [pe.withStroke(linewidth=3.0, foreground="#000000")]

    for row_idx, (sc_id, title_prefix, vmin, vmax, add_fire) in enumerate((
        ("city", "CITY VV", -20.0, 2.0, False),
        ("forest", "FOREST VH + ГАРЬ", -24.0, -8.0, True),
    )):
        sc = SCENES_REGISTRY[sc_id]
        vv, vh, _, _, _ = load_scene_rasters(sc, "spring")
        H, W = vv.shape
        sd = np.load(sc.seasons_file)
        avail = [s for s in ("winter", "spring", "summer", "autumn") if f"{s}_vv" in sd and f"{s}_vh" in sd]
        in_s, _ = split_temporal_holdout(avail, "spring")
        s_idx = {n: i for i, n in enumerate(avail)}
        st_vv, st_vh = [], []
        for s in in_s:
            av, ah = sd[f"{s}_vv"].astype(np.float32), sd[f"{s}_vh"].astype(np.float32)
            if av.shape != (H, W):
                av = np.array(Image.fromarray(av).resize((W, H), Image.Resampling.BILINEAR))
                ah = np.array(Image.fromarray(ah).resize((W, H), Image.Resampling.BILINEAR))
            st_vv.append(av)
            st_vh.append(ah)
        t_idx = in_s.index("spring")
        t_pos = [s_idx[s] for s in in_s]

        cy, cx = H // 2, W // 2
        if add_fire:
            rs = 32
            vv_in, vh_in = vv.copy(), vh.copy()
            vv_in[cy - rs : cy + rs, cx - rs : cx + rs] *= 10.0 ** (-2.0 / 10.0)
            vh_in[cy - rs : cy + rs, cx - rs : cx + rs] *= 10.0 ** (-3.0 / 10.0)
            st_vv[t_idx] = vv_in
            st_vh[t_idx] = vh_in
        else:
            vv_in, vh_in = vv, vh

        cr = 100
        y0, y1, x0, x1 = cy - cr, cy + cr, cx - cr, cx + cr

        for col_idx, (lbl, cfg) in enumerate(panels_cfg):
            ax = axes[row_idx, col_idx]
            if cfg is None:
                img_show = vh_in if add_fire else vv_in
            else:
                ovv, ovh = exec_cfg(cfg, vv_in, vh_in, st_vv, st_vh, t_idx, t_pos, sc_id, dev)
                img_show = ovh if add_fire else ovv
            crop = to_db_norm(img_show[y0:y1, x0:x1], vmin=vmin, vmax=vmax)
            ax.imshow(crop, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#3a3f4b")
                sp.set_linewidth(1.0)
            if row_idx == 0:
                ax.set_title(lbl, color="#FFFFFF", fontsize=12, fontweight="bold", pad=8, path_effects=stroke_dark)
            if col_idx == 0:
                ax.text(
                    6, 18, title_prefix, color="#FFE066", fontsize=11, fontweight="bold",
                    path_effects=stroke_dark, zorder=10,
                )
            if add_fire:
                # Контур истинной гари 64x64 по центру кропа (100-32=68..132)
                rect = plt.Rectangle((68, 68), 64, 64, fill=False, edgecolor="#FF4D4F", linewidth=1.5, linestyle="--", zorder=8)
                ax.add_patch(rect)

    plt.tight_layout(pad=0.8)
    out_png = os.path.join(run_dir, "rabasar_edges_and_fire_comparison.png")
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Сохранена визуализация: {out_png}", flush=True)


if __name__ == "__main__":
    main()
