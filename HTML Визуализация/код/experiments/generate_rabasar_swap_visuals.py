# -*- coding: utf-8 -*-
"""Генерирует визуализации для абляции замены денойзера RABASAR (Правило 11:
крупный тезисный текст, контрастная обводка, отсутствие перекрытий):
1. rabasar_swap_pareto.png — 2-панельный Парето-анализ всех 62+28 конфигураций.
2. rabasar_swap_crops.png  — нативные кропы CITY VV и FOREST VH + ГАРЬ для 7 ключевых денойзеров.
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
import filters_proposed
import filters_literature_315 as flit
from run_rabasar_denoiser_swap_ablation import (
    ABLATION_ROOT,
    build_stage1_grid,
    exec_swap_cfg,
)
from temporal_holdout import split_temporal_holdout
from train_rabasar_dl_ablation import select_device


STROKE_DARK = [pe.Stroke(linewidth=3.2, foreground="black"), pe.Normal()]
STROKE_LIGHT = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]


def make_pareto_plot(s1_rows, s2_rows, out_png: str) -> None:
    fam_styles = {
        "0_rpn_ref": ("#e53935", "X", "RPN эталоны (42/42.5/42.1)"),
        "1_dl_other": ("#fb8c00", "D", "Другие DL-сети"),
        "2_classical": ("#1e88e5", "o", "Классические SAR"),
        "3_nonlocal": ("#43a047", "s", "Нелокальные / патчевые"),
        "4_variational": ("#8e24aa", "^", "Вариационные / PDE"),
        "5_log_zfisher": ("#00acc1", "P", "Лог- и z-Fisher"),
    }
    all_rows = s1_rows + s2_rows

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 7.2), dpi=160)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    # Панель 1: J1 score vs Dynamic Edge Width (W_dy)
    for fam, (col, mk, lbl) in fam_styles.items():
        pts = [r for r in s1_rows if r["family"] == fam and float(r["dynamic_width_px"]) <= 7.5]
        xs = [float(r["dynamic_width_px"]) for r in pts]
        ys = [float(r["judge1_score"]) for r in pts]
        sz = [max(35.0, float(r["enl"]) * 8.5) for r in pts]
        ax1.scatter(xs, ys, c=col, marker=mk, s=sz, alpha=0.82, edgecolors="#111111", linewidths=0.8, label=lbl, zorder=3)

    ax1.set_xlabel("Ширина динамической границы W_dy (px, меньше = резче)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Судья 1 — J1 score (выше = физичнее остаток)", fontsize=12, fontweight="bold")
    ax1.set_title("A. Резкость новых границ vs Физичность остатка (размер = ENL)", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlim(0.4, 7.2)
    ax1.set_ylim(0.18, 0.76)

    ann1 = [
        ("S1_am_rpn_synth_42_5", "42.5 RPN synth", (4.85, 0.215)),
        ("S1_am_rpn_old", "42 RPN old", (5.55, 0.275)),
        ("S1_am_boxcar_ctrl", "boxcar 7×7", (3.85, 0.260)),
        ("S1_loo_joint_ftv", "LOO+joint_ftv", (1.28, 0.515)),
        ("S1_loo_gamma_map", "LOO+gamma_map", (0.85, 0.455)),
        ("S1_loo_tau_p", "LOO+tau_p", (2.82, 0.578)),
        ("S1_loo_ppb_gamma", "LOO+ppb_gamma", (2.15, 0.548)),
        ("S1_loo_sd_nagao", "LOO+sd_nagao", (2.95, 0.528)),
        ("S1_loo_gr2r_gamma", "LOO+gr2r_gamma", (2.25, 0.425)),
        ("S1_am_cf_nls_yj", "AM+cf_nls_yj", (1.42, 0.340)),
        ("S1_am_log_nlm", "AM+log_nlm", (2.05, 0.310)),
        ("S1_loo_log_wavelet_bayes", "LOO+log_wav", (3.45, 0.485)),
        ("S1_am_ratio_rpn_v2_cv", "42.1 ratio_v2", (3.12, 0.700)),
    ]
    by_id = {r["config_id"]: r for r in all_rows}
    for cid, text, (tx, ty) in ann1:
        r = by_id.get(cid)
        if not r:
            continue
        x, y = float(r["dynamic_width_px"]), float(r["judge1_score"])
        ax1.annotate(
            text, xy=(x, y), xytext=(tx, ty), fontsize=9.5, fontweight="bold", color="#111111",
            path_effects=STROKE_LIGHT, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.9, shrinkA=2, shrinkB=4),
        )

    # Панель 2: ENL vs |FireEdge| (дБ)
    for fam, (col, mk, lbl) in fam_styles.items():
        pts = [r for r in s1_rows if r["family"] == fam]
        xs = [abs(float(r["fire_edge_vh_db"])) for r in pts]
        ys = [float(r["enl"]) for r in pts]
        ax2.scatter(xs, ys, c=col, marker=mk, s=95, alpha=0.84, edgecolors="#111111", linewidths=0.8, label=lbl, zorder=3)

    ax2.set_xlabel("Контраст границы гари |FireEdge VH| (дБ, истина 2.89 дБ)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("ENL — подавление спекла (выше = чище)", fontsize=12, fontweight="bold")
    ax2.set_title("B. Гладкость фона (ENL) vs Контраст границы пожара", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlim(0.8, 2.95)
    ax2.set_ylim(5.5, 16.5)

    ann2 = [
        ("S1_am_rpn_old", "42 RPN old", (1.02, 7.3)),
        ("S1_am_rpn_synth_42_5", "42.5 RPN synth", (1.28, 10.0)),
        ("S1_am_boxcar_ctrl", "boxcar 7×7", (1.42, 13.3)),
        ("S1_am_log_nlm", "AM+log_nlm (ENL 15.5)", (1.72, 15.85)),
        ("S1_loo_log_guided", "LOO+log_guided", (1.42, 15.35)),
        ("S1_am_cf_nls_yj", "AM+cf_nls_yj", (2.15, 15.1)),
        ("S1_am_joint_ftv", "AM+joint_ftv", (2.32, 14.2)),
        ("S1_loo_joint_ftv", "LOO+joint_ftv", (2.42, 13.3)),
        ("S1_am_sd_nagao", "AM+sd_nagao", (2.05, 12.1)),
        ("S1_loo_rulog_admm", "LOO+rulog", (2.52, 11.1)),
        ("S1_loo_gr2r_gamma", "LOO+gr2r", (1.88, 9.2)),
    ]
    for cid, text, (tx, ty) in ann2:
        r = by_id.get(cid)
        if not r:
            continue
        x, y = abs(float(r["fire_edge_vh_db"])), float(r["enl"])
        ax2.annotate(
            text, xy=(x, y), xytext=(tx, ty), fontsize=9.5, fontweight="bold", color="#111111",
            path_effects=STROKE_LIGHT, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.9, shrinkA=2, shrinkB=4),
        )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=10, frameon=True, facecolor="#ffffff", edgecolor="#cccccc", bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 1.0])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def make_crops_plot(manifest, out_png: str) -> None:
    dev = select_device()
    flit.device = dev
    filters_suite.device = dev

    s1_by_id = {c["id"]: c for c in build_stage1_grid()}
    s2_by_id = {c["id"]: c for c in manifest.get("stage2_grid", [])}
    all_cfgs = {**s1_by_id, **s2_by_id}

    panels = [
        ("RAW", None),
        ("42.5 AM+rpn_synth", all_cfgs["S1_am_rpn_synth_42_5"]),
        ("AM+boxcar 7×7", all_cfgs["S1_am_boxcar_ctrl"]),
        ("LOO+joint_ftv", all_cfgs["S1_loo_joint_ftv"]),
        ("AM+log_nlm", all_cfgs["S1_am_log_nlm"]),
        ("AM+cf_nls_yj", all_cfgs["S1_am_cf_nls_yj"]),
        ("LOO+gr2r_gamma", all_cfgs["S1_loo_gr2r_gamma"]),
    ]

    # Загружаем city и forest + гарь
    def _load_sc(sc_id: str):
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
        return vv, vh, st_vv, st_vh, in_s.index("spring"), [s_idx[s] for s in in_s]

    c_vv, c_vh, c_sv, c_sh, c_ti, c_tp = _load_sc("city")
    f_vv, f_vh, f_sv, f_sh, f_ti, f_tp = _load_sc("forest")
    Hf, Wf = f_vv.shape
    cy, cx, rs = Hf // 2, Wf // 2, 32
    f_vv_fire = f_vv.copy()
    f_vh_fire = f_vh.copy()
    f_vv_fire[cy - rs : cy + rs, cx - rs : cx + rs] *= 10.0 ** (-2.0 / 10.0)
    f_vh_fire[cy - rs : cy + rs, cx - rs : cx + rs] *= 10.0 ** (-3.0 / 10.0)
    f_sv_fire = [a.copy() for a in f_sv]
    f_sh_fire = [a.copy() for a in f_sh]
    f_sv_fire[f_ti] = f_vv_fire
    f_sh_fire[f_ti] = f_vh_fire

    # Кроп city (развязка МКАД) и кроп forest (центр с гарью)
    y0c, x0c, szc = 420, 220, 220
    y0f, x0f, szf = cy - 95, cx - 95, 190

    fig, axes = plt.subplots(2, len(panels), figsize=(3.2 * len(panels), 6.6), dpi=160)
    fig.patch.set_facecolor("#121417")

    for col, (title, cfg) in enumerate(panels):
        if cfg is None:
            oc_vv = c_vv
            of_vh = f_vh_fire
        else:
            oc_vv, _ = exec_swap_cfg(cfg, c_vv, c_vh, c_sv, c_sh, c_ti, c_tp, "city", dev)
            _, of_vh = exec_swap_cfg(cfg, f_vv_fire, f_vh_fire, f_sv_fire, f_sh_fire, f_ti, f_tp, "forest", dev)

        crop_c = 10.0 * np.log10(np.maximum(oc_vv[y0c : y0c + szc, x0c : x0c + szc], 1e-6))
        crop_f = 10.0 * np.log10(np.maximum(of_vh[y0f : y0f + szf, x0f : x0f + szf], 1e-6))

        ax_c = axes[0, col]
        ax_f = axes[1, col]
        ax_c.imshow(crop_c, cmap="gray", vmin=-18.0, vmax=-1.0, interpolation="nearest")
        ax_f.imshow(crop_f, cmap="gray", vmin=-23.0, vmax=-11.0, interpolation="nearest")

        # Контур гари на forest
        rect = plt.Rectangle((95 - rs, 95 - rs), 2 * rs, 2 * rs, fill=False, edgecolor="#ff3d3d", linewidth=1.3, linestyle="--")
        ax_f.add_patch(rect)

        ax_c.set_title(title, color="#ffffff", fontsize=11.5, fontweight="bold", pad=6, path_effects=STROKE_DARK)
        for ax in (ax_c, ax_f):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#2c3038")

    axes[0, 0].text(6, 18, "CITY VV", color="#ffe066", fontsize=11, fontweight="bold", path_effects=STROKE_DARK)
    axes[1, 0].text(6, 18, "FOREST VH + ГАРЬ", color="#ffe066", fontsize=11, fontweight="bold", path_effects=STROKE_DARK)

    fig.tight_layout(pad=0.6)
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    with open(os.path.join(ABLATION_ROOT, "latest_rabasar_swap_run.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    out_dir = os.path.join(PROJECT_DIR, manifest["output_dir"])
    with open(os.path.join(out_dir, "rabasar_swap_stage1_summary.csv"), "r", encoding="utf-8-sig") as f:
        s1_rows = list(csv.DictReader(f))
    with open(os.path.join(out_dir, "rabasar_swap_stage2_tuning.csv"), "r", encoding="utf-8-sig") as f:
        s2_rows = list(csv.DictReader(f))

    p1 = os.path.join(out_dir, "rabasar_swap_pareto.png")
    p2 = os.path.join(out_dir, "rabasar_swap_crops.png")
    make_pareto_plot(s1_rows, s2_rows, p1)
    print(f"[OK] {p1}", flush=True)
    make_crops_plot(manifest, p2)
    print(f"[OK] {p2}", flush=True)


if __name__ == "__main__":
    main()
