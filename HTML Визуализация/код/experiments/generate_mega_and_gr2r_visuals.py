# -*- coding: utf-8 -*-
"""Генерирует 2 итоговые визуализации (Правило 11: контрастный крупный текст, 0 перекрытий):
1. rabasar_mega_run_20261216/rabasar_61_denoisers_master_pareto.png — сводка всех 61 денойзера (122 конфига, 9 семейств).
2. gr2r_ext_run_20261216/gr2r_42_12_extensive_ablation.png — 4-панельный разбор 56 конфигов 42.12 GR2R.
"""

from __future__ import annotations

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

STROKE_LIGHT = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]


def make_61_pareto(csv_path: str, out_png: str) -> None:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    fam_styles = {
        "0_rpn_ref": ("#e53935", "X", "RPN (42/42.5/42.1)"),
        "1_dl_other": ("#fb8c00", "D", "Другие DL"),
        "2_classical": ("#1e88e5", "o", "Классические SAR"),
        "3_nonlocal": ("#43a047", "s", "Нелокальные"),
        "4_variational": ("#8e24aa", "^", "Вариационные / PDE"),
        "5_log_zfisher": ("#00acc1", "P", "Лог- и z-Fisher"),
        "6_matrix_lowrank": ("#6d4c41", "v", "Низкоранговые (WNNM/PCA/RPCA)"),
        "7_wavelet_freq": ("#d81b60", "*", "Вейвлеты / DCT / FFT"),
        "8_hybrid": ("#3949ab", "h", "Гибриды"),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 7.6), dpi=160)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in (ax1, ax2):
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    for fam, (col, mk, lbl) in fam_styles.items():
        pts = [r for r in rows if r["family"] == fam and float(r["dynamic_width_px"]) <= 7.2]
        if not pts:
            continue
        ax1.scatter(
            [float(r["dynamic_width_px"]) for r in pts],
            [float(r["judge1_score"]) for r in pts],
            c=col, marker=mk, s=[max(40.0, float(r["enl"]) * 8.0) for r in pts],
            alpha=0.82, edgecolors="#111111", linewidths=0.75, label=lbl, zorder=3,
        )
        ax2.scatter(
            [abs(float(r["fire_edge_vh_db"])) for r in pts],
            [float(r["enl"]) for r in pts],
            c=col, marker=mk, s=90, alpha=0.82, edgecolors="#111111", linewidths=0.75, zorder=3,
        )

    ax1.set_xlabel("Ширина динамической границы W_dy (px, меньше = резче)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Судья 1 — J1 score (выше = физичнее)", fontsize=12, fontweight="bold")
    ax1.set_title("A. Все 61 денойзер (122 конф.): Резкость границ vs Судья 1", fontsize=13, fontweight="bold", pad=10)
    ax1.set_xlim(0.45, 7.1)
    ax1.set_ylim(0.18, 0.76)

    ax2.set_xlabel("Контраст границы гари |FireEdge VH| (дБ, истина 2.89)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("ENL — подавление спекла (выше = чище)", fontsize=12, fontweight="bold")
    ax2.set_title("B. Все 61 денойзер: Гладкость фона (ENL) vs Контраст гари", fontsize=13, fontweight="bold", pad=10)
    ax2.set_xlim(0.85, 2.98)
    ax2.set_ylim(5.5, 16.5)

    by_id = {r["config_id"]: r for r in rows}
    ann1 = [
        ("S1_am_ratio_rpn_v2_cv", "42.1 ratio_v2", (3.30, 0.70)),
        ("M1_loo_log_kuwahara", "LOO+kuwahara (8/8!)", (1.15, 0.645)),
        ("M1_am_log_kuwahara", "AM+kuwahara", (1.15, 0.570)),
        ("S1_loo_tau_p", "LOO+tau_p", (3.00, 0.595)),
        ("M1_loo_log_swt_bivariate", "LOO+swt_biv", (3.35, 0.545)),
        ("M1_loo_log_fft_wiener", "LOO+fft_wiener", (1.60, 0.530)),
        ("M1_loo_log_dct_hard", "LOO+dct_hard", (1.75, 0.492)),
        ("S1_loo_joint_ftv", "LOO+joint_ftv", (0.55, 0.478)),
        ("S1_loo_gr2r_gamma", "42.12 gr2r", (3.55, 0.482)),
        ("M1_am_log_wnnm_lite", "AM+wnnm", (0.52, 0.255)),
        ("M1_am_log_tv_chambolle", "AM+tv_chamb", (1.58, 0.345)),
        ("S1_am_log_nlm", "AM+log_nlm", (2.30, 0.265)),
        ("S1_am_boxcar_ctrl", "boxcar 7×7", (3.85, 0.235)),
        ("S1_am_rpn_synth_42_5", "42.5 RPN", (4.85, 0.205)),
        ("S1_am_rpn_old", "42 RPN old", (5.55, 0.310)),
    ]
    for cid, txt, (tx, ty) in ann1:
        r = by_id.get(cid)
        if not r:
            continue
        ax1.annotate(
            txt, xy=(float(r["dynamic_width_px"]), float(r["judge1_score"])), xytext=(tx, ty),
            fontsize=9.0, fontweight="bold", color="#111111", path_effects=STROKE_LIGHT, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.85, shrinkA=2, shrinkB=4),
        )

    ann2 = [
        ("S1_am_log_nlm", "AM+log_nlm (15.5)", (1.58, 15.95)),
        ("M1_am_hybrid_ftv_nlm", "AM+ftv_nlm (15.4)", (2.15, 15.65)),
        ("M1_am_log_tv_chambolle", "AM+tv_chamb (14.9)", (2.28, 15.10)),
        ("S1_am_cf_nls_yj", "AM+cf_nls (14.7)", (2.42, 14.55)),
        ("M1_am_log_wnnm_lite", "AM+wnnm (14.1)", (2.45, 13.95)),
        ("M1_am_log_dct_hard", "AM+dct_hard (13.9)", (2.48, 13.35)),
        ("S1_loo_joint_ftv", "LOO+joint_ftv", (2.52, 12.75)),
        ("M1_am_log_kuwahara", "AM+kuwahara (2.70дБ)", (2.20, 7.65)),
        ("S1_loo_gr2r_gamma", "42.12 gr2r", (1.76, 8.95)),
        ("S1_am_boxcar_ctrl", "boxcar 7×7", (1.32, 13.20)),
        ("S1_am_rpn_synth_42_5", "42.5 RPN", (1.18, 10.10)),
        ("S1_am_rpn_old", "42 RPN old", (1.02, 7.35)),
    ]
    for cid, txt, (tx, ty) in ann2:
        r = by_id.get(cid)
        if not r:
            continue
        ax2.annotate(
            txt, xy=(abs(float(r["fire_edge_vh_db"])), float(r["enl"])), xytext=(tx, ty),
            fontsize=9.0, fontweight="bold", color="#111111", path_effects=STROKE_LIGHT, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#444444", lw=0.85, shrinkA=2, shrinkB=4),
        )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.5, frameon=True, facecolor="#ffffff", edgecolor="#cccccc", bbox_to_anchor=(0.5, 0.008))
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def make_gr2r_ablation_plot(csv_path: str, out_png: str) -> None:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
    by_id = {r["config_id"]: r for r in rows}

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes.ravel():
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    # 1. Аудит весов и утечки (G1)
    ax = axes[0, 0]
    w_keys = [
        ("old_disk\n(in-sample)", "G1_loo_old_disk", "G1_am_old_disk"),
        ("synth_l44\n(0 реал.)", "G1_loo_synth_l44", "G1_am_synth_l44"),
        ("synth_multiL\n(0 реал.)", "G1_loo_synth_multiL", "G1_am_synth_multiL"),
        ("synth_stv\n(0 реал.)", "G1_loo_synth_strong_tv", "G1_am_synth_strong_tv"),
        ("cv_oos\n(2-fold)", "G1_loo_cv_oos", "G1_am_cv_oos"),
    ]
    xs = list(range(len(w_keys)))
    j1_loo = [float(by_id[k[1]]["judge1_score"]) for k in w_keys]
    j1_am = [float(by_id[k[2]]["judge1_score"]) for k in w_keys]
    b1 = ax.bar([x - 0.18 for x in xs], j1_loo, width=0.34, color="#1e88e5", edgecolor="#111", label="LOO")
    b2 = ax.bar([x + 0.18 for x in xs], j1_am, width=0.34, color="#fb8c00", edgecolor="#111", label="AM")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", path_effects=STROKE_LIGHT)
    ax.set_xticks(xs)
    ax.set_xticklabels([k[0] for k in w_keys], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Судья 1 (J1 score)", fontsize=11, fontweight="bold")
    ax.set_ylim(0.0, 0.64)
    ax.set_title("A. Аудит весов и утечки 42.12 (0-leak синтетика бьёт old_disk!)", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=9.5)

    # 2. Свип alpha_split (лечение UNDER_SMOOTH)
    ax = axes[0, 1]
    alphas = [0.00, 0.15, 0.25, 0.32, 0.38, 0.44, 0.49]
    old_ids = ["G2_loo_old_a00", "G2_loo_old_a15", "G3_loo_old_Lratio", "G2_loo_old_a32", "G2_loo_old_a38", "G2_loo_old_a44", "G2_loo_old_a49"]
    mul_ids = ["G2_loo_multiL_a00", "G2_loo_multiL_a15", "G1_loo_synth_multiL", "G2_loo_multiL_a32", "G2_loo_multiL_a38", "G2_loo_multiL_a44", "G2_loo_multiL_a49"]
    ax.plot(alphas, [float(by_id[i]["judge1_score"]) for i in old_ids], "o-", lw=2.3, color="#e53935", label="J1 old_disk (L_ratio)")
    ax.plot(alphas, [float(by_id[i]["judge1_score"]) for i in mul_ids], "s-", lw=2.3, color="#43a047", label="J1 synth_multiL (0-leak)")
    ax2 = ax.twinx()
    ax2.plot(alphas, [float(by_id[i]["d_rho"]) for i in old_ids], "o--", lw=1.6, color="#e53935", alpha=0.65, label="d_rho old")
    ax2.plot(alphas, [float(by_id[i]["d_rho"]) for i in mul_ids], "s--", lw=1.6, color="#43a047", alpha=0.65, label="d_rho multiL")
    ax2.axhspan(-0.15, 0.10, color="#43a047", alpha=0.10)
    ax2.axhline(0.0, color="#333", ls=":", lw=1.0)
    ax.set_xlabel("alpha_split (сила Beta-split сглаживания)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Судья 1 (J1 score)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("d_rho (зелёная зона = PASS [-0.15..+0.10])", fontsize=10, fontweight="bold")
    ax.set_title("B. Свип alpha_split: оптимум 0.25–0.35 выводит d_rho в зону PASS", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    # 3. mc_samples: точность vs время
    ax = axes[1, 0]
    mcs = [1, 2, 4, 8, 16]
    mc_ids = ["G4_loo_multiL_mc01", "G4_loo_multiL_mc02", "G1_loo_synth_multiL", "G4_loo_multiL_mc08", "G4_loo_multiL_mc16"]
    times = [float(by_id[i]["time_ms_avg"]) for i in mc_ids]
    j1s = [float(by_id[i]["judge1_score"]) for i in mc_ids]
    enls = [float(by_id[i]["enl"]) for i in mc_ids]
    ax.plot(mcs, j1s, "o-", lw=2.4, color="#1e88e5", label="J1 score")
    ax_r = ax.twinx()
    ax_r.plot(mcs, enls, "s-", lw=2.4, color="#8e24aa", label="ENL")
    for x, y, t in zip(mcs, j1s, times):
        dy = -0.024 if x == 2 else 0.015
        ax.annotate(f"{t:.0f}мс", xy=(x, y), xytext=(x, y + dy), ha="center", fontsize=9, fontweight="bold", path_effects=STROKE_LIGHT, zorder=6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(mcs)
    ax.set_xticklabels([str(m) for m in mcs], fontsize=10, fontweight="bold")
    ax.set_xlabel("mc_samples (число проходов Монте-Карло)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Судья 1 (J1 score)", fontsize=11, fontweight="bold", color="#1e88e5")
    ax_r.set_ylabel("ENL (гладкость)", fontsize=11, fontweight="bold", color="#8e24aa")
    ax.set_ylim(0.42, 0.65)
    ax_r.set_ylim(9.0, 13.8)
    ax.set_title("C. Монте-Карло (synth_multiL): mc=1 даёт J1=0.599 за 563 мс!", fontsize=11.5, fontweight="bold")

    # 4. Лучшие конфигурации 42.12 (J1 vs J2, цвет = ENL)
    ax = axes[1, 1]
    sc = ax.scatter(
        [float(r["judge2_rmse_pct"]) for r in rows if float(r["judge2_rmse_pct"]) < 82],
        [float(r["judge1_score"]) for r in rows if float(r["judge2_rmse_pct"]) < 82],
        c=[float(r["enl"]) for r in rows if float(r["judge2_rmse_pct"]) < 82],
        cmap="viridis", s=85, edgecolors="#111", linewidths=0.75, zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("ENL", fontsize=10, fontweight="bold")
    ann4 = [
        ("G4_loo_multiL_mc01", "multiL mc=1 (7/8, 563мс)", (69.6, 0.606)),
        ("G5_median_multiL_a35", "median+multiL (7/8)", (73.0, 0.585)),
        ("G3_loo_old_Lratio", "old+L_ratio (7/8, BH=0.00)", (73.9, 0.558)),
        ("G6_loo_old_2pass_a25", "old 2-pass (8/8!)", (64.2, 0.562)),
        ("G1_loo_synth_l44", "synth_l44 (6/8)", (64.2, 0.525)),
        ("G1_loo_old_disk", "исх. 42.12 (5/8)", (75.2, 0.458)),
        ("G1_am_synth_multiL", "AM+multiL (ENL 13.2)", (64.1, 0.395)),
    ]
    for cid, txt, (tx, ty) in ann4:
        r = by_id.get(cid)
        if not r:
            continue
        ax.annotate(
            txt, xy=(float(r["judge2_rmse_pct"]), float(r["judge1_score"])), xytext=(tx, ty),
            fontsize=8.8, fontweight="bold", color="#111111", path_effects=STROKE_LIGHT, zorder=6,
            arrowprops=dict(arrowstyle="-", color="#444", lw=0.85, shrinkA=2, shrinkB=4),
        )
    ax.set_xlabel("Судья 2 — J2 RMSE (%, ниже = лучше)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Судья 1 — J1 score (выше = лучше)", fontsize=11, fontweight="bold")
    ax.set_xlim(63.2, 79.5)
    ax.set_ylim(0.28, 0.64)
    ax.set_title("D. Все 56 конфигураций 42.12: J1 vs J2 (цвет = ENL)", fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    ab = os.path.join("HTML Визуализация", "результаты_фильтрации", "ablation")
    p1 = os.path.join(ab, "rabasar_mega_run_20261216", "rabasar_61_denoisers_master_pareto.png")
    p2 = os.path.join(ab, "gr2r_ext_run_20261216", "gr2r_42_12_extensive_ablation.png")
    make_61_pareto(os.path.join(ab, "rabasar_mega_run_20261216", "rabasar_all_61_denoisers_122cfg_summary.csv"), p1)
    make_gr2r_ablation_plot(os.path.join(ab, "gr2r_ext_run_20261216", "gr2r_ext_56cfg_summary.csv"), p2)
    print("[OK]", p1)
    print("[OK]", p2)


if __name__ == "__main__":
    main()
