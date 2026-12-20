# -*- coding: utf-8 -*-
"""Генерация всех визуализаций задачи «Сезонные окна RABASAR» (Правило 11:
контрастные подложки, крупный тезисный текст, 0 перекрытий):
  - fig1_season_coldstart_curves.png
  - fig2_coldstart_crops_comparison.png
  - fig3a_frames_winter_snow.png
  - fig3b_frames_spring_transition.png
  - fig3c_frames_summer_veg.png
  - fig3d_frames_autumn_senescence.png
  - fig4_2023_vs_2024_phenology_and_detection.png
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.patches as patches
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(TASK_DIR, "data")
RES_DIR = os.path.join(TASK_DIR, "results")

STROKE_W = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
STROKE_B = [pe.Stroke(linewidth=3.0, foreground="black"), pe.Normal()]


def sar_false_color_rgb(vv: np.ndarray, vh: np.ndarray) -> np.ndarray:
    """Единая фиксированная цветовая шкала SAR для всех 59 дат 2023–2024:
    R = VV [-16 .. -4 дБ], G = VH [-22 .. -10 дБ], B = VH/VV [-8.0 .. -3.5 дБ].
    Позволяет визуально видеть снег (тёмный/красноватый), голые палки (голубой оттенок),
    вегетацию (ровный зелёно-жёлтый) и заморозки (резкое потемнение).
    """
    vv_db = 10.0 * np.log10(np.maximum(vv, 1e-6))
    vh_db = 10.0 * np.log10(np.maximum(vh, 1e-6))
    cr_db = vh_db - vv_db
    r = np.clip((vv_db - (-16.0)) / 12.0, 0.0, 1.0)
    g = np.clip((vh_db - (-22.0)) / 12.0, 0.0, 1.0)
    b = np.clip((cr_db - (-8.0)) / 4.5, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def make_fig1_coldstart_curves() -> None:
    rows = list(csv.DictReader(open(os.path.join(RES_DIR, "season_coldstart_metrics.csv"), encoding="utf-8-sig")))
    th_rows = list(csv.DictReader(open(os.path.join(RES_DIR, "season_fullspeed_thresholds.csv"), encoding="utf-8-sig")))

    def filt(season: str, strategy: str, denoiser: str):
        return sorted(
            [r for r in rows if r["season"] == season and r["strategy"] == strategy and r["denoiser"] == denoiser],
            key=lambda x: int(x["m_window"]),
        )

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.0), dpi=160)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes.ravel():
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    # --- Panel A: ENL vs M across seasons & denoisers ---
    ax = axes[0, 0]
    ax.axvspan(1.0, 2.5, color="#e53935", alpha=0.09, label="Холодный старт (M=1–2)")
    ax.axvspan(2.5, 5.5, color="#fb8c00", alpha=0.09, label="Разгон (M=3–5)")
    ax.axvspan(7.5, 11.5, color="#43a047", alpha=0.10, label="Полные обороты (M>=8)")

    for lbl, sea, dn, col, mk, ls in [
        ("Лето: SD-Nagao (42.3)", "summer_veg", "sd_nagao", "#1e88e5", "o", "-"),
        ("Лето: Kuwahara (8/8)", "summer_veg", "log_kuwahara", "#43a047", "s", "-"),
        ("Лето: GR2R 0-leak", "summer_veg", "gr2r_ext", "#8e24aa", "^", "-"),
        ("Зима: SD-Nagao", "winter_snow", "sd_nagao", "#00acc1", "D", "--"),
        ("Осень: SD-Nagao", "autumn_bare", "sd_nagao", "#fb8c00", "v", "--"),
    ]:
        pts = filt(sea, "causal_same_season", dn)
        ax.plot([int(p["m_window"]) for p in pts], [float(p["enl"]) for p in pts],
                marker=mk, ls=ls, lw=2.2, color=col, label=lbl, zorder=4)

    # Кросс-год 2023 + BWAM (день 1 лета!)
    cy_sum = filt("summer_veg", "cross_year_2023_bwam", "sd_nagao")
    if cy_sum:
        y_cy = float(cy_sum[0]["enl"])
        ax.scatter([1.15], [y_cy], s=180, marker="*", color="#2e7d32", edgecolors="#111", zorder=6)
        ax.annotate(f"Кросс-год 2023\n(день 1: ENL={y_cy:.1f})", xy=(1.15, y_cy), xytext=(5.6, 25.2),
                    fontsize=9, fontweight="bold", color="#1b5e20", path_effects=STROKE_W,
                    arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.2, connectionstyle="arc3,rad=-0.10"))

    # Single-date TAU-P (M=1)
    st_sum = filt("summer_veg", "single_tau_p", "single_tau_p")
    if st_sum:
        y_st = float(st_sum[0]["enl"])
        ax.scatter([1.0], [y_st], s=110, marker="P", color="#d81b60", edgecolors="#111", zorder=6)
        ax.annotate(f"23. TAU-P (M=1)\nENL={y_st:.1f}", xy=(1.0, y_st), xytext=(1.9, y_st - 1.5),
                    fontsize=8.8, fontweight="bold", color="#880e4f", path_effects=STROKE_W,
                    arrowprops=dict(arrowstyle="->", color="#880e4f", lw=1.1))

    ax.set_xlabel("Размер каузального окна M (кадров одного сезона)", fontsize=11, fontweight="bold")
    ax.set_ylabel("ENL (подавление спекла, выше = чище)", fontsize=11, fontweight="bold")
    ax.set_title("A. Потеря подавления спекла (ENL) на холодном старте", fontsize=12, fontweight="bold")
    ax.set_xlim(0.7, 11.4)
    ax.set_ylim(7.8, 28.2)
    ax.legend(fontsize=8.2, loc="lower right", ncol=2)

    # --- Panel B: Same-season J2 RMSE% vs M + Bias VH + Previous-Season Mix ---
    ax = axes[0, 1]
    ax.axvspan(1.0, 2.5, color="#e53935", alpha=0.09)
    ax.axvspan(2.5, 5.5, color="#fb8c00", alpha=0.09)
    ax.axvspan(7.5, 11.5, color="#43a047", alpha=0.10)
    for lbl, sea, dn, col, mk in [
        ("Лето: SD-Nagao (42.3)", "summer_veg", "sd_nagao", "#1e88e5", "o"),
        ("Лето: GR2R 0-leak", "summer_veg", "gr2r_ext", "#8e24aa", "^"),
        ("Осень: SD-Nagao", "autumn_bare", "sd_nagao", "#fb8c00", "v"),
    ]:
        pts = filt(sea, "causal_same_season", dn)
        ax.plot([int(p["m_window"]) for p in pts], [float(p["j2_same_season_rmse_pct"]) for p in pts],
                marker=mk, lw=2.2, color=col, label=lbl, zorder=4)

    # Bias VH (дБ) на второй оси — показывает 10-кратный рост смещения при M=2!
    ax_b = ax.twinx()
    pts_s = filt("summer_veg", "causal_same_season", "sd_nagao")
    ax_b.plot([int(p["m_window"]) for p in pts_s], [abs(float(p["bias_vh_db"])) for p in pts_s],
              "s--", lw=1.9, color="#c62828", alpha=0.85, label="|Bias VH| SD-Nagao (дБ)")
    ax_b.set_ylabel("|Bias VH| (дБ, ниже = точнее)", fontsize=10.2, fontweight="bold", color="#c62828")
    ax_b.set_ylim(0.0, 0.28)

    mix_s = filt("summer_veg", "mix_prev_season_M6_loo", "sd_nagao")
    if mix_s:
        ym = float(mix_s[0]["j2_same_season_rmse_pct"])
        ax.scatter([6.0], [ym], s=150, marker="X", color="#c62828", edgecolors="#111", zorder=7)
        ax.annotate(f"Лето+зима (M=6)\nRMSE={ym:.1f}%", xy=(6.0, ym), xytext=(6.6, ym + 4.3),
                    fontsize=8.6, fontweight="bold", color="#b71c1c", path_effects=STROKE_W,
                    arrowprops=dict(arrowstyle="->", color="#b71c1c", lw=1.1))
    if cy_sum:
        ycy2 = float(cy_sum[0]["j2_same_season_rmse_pct"])
        bcy2 = abs(float(cy_sum[0]["bias_vh_db"]))
        ax.scatter([1.15], [ycy2], s=170, marker="*", color="#2e7d32", edgecolors="#111", zorder=7)
        ax.annotate(f"Кросс-год 2023+BWAM\n(день 1: {ycy2:.1f}%, |B|={bcy2:.3f})", xy=(1.15, ycy2), xytext=(0.95, 10.0),
                    fontsize=8.6, fontweight="bold", color="#1b5e20", path_effects=STROKE_W,
                    arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.1))

    ax.set_xlabel("Размер окна M (кадров)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ошибка J2 RMSE к эталону сезона (%, ниже = лучше)", fontsize=10.2, fontweight="bold")
    ax.set_title("B. Падение ошибки J2 и смещения |Bias VH| с ростом окна M", fontsize=12, fontweight="bold")
    ax.set_xlim(0.7, 11.4)
    ax.set_ylim(9.0, 26.5)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_b.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8.2, loc="upper right")

    # --- Panel C: Fire CNR vs M + Theoretical Denominator Noise Share ---
    ax = axes[1, 0]
    pts_sd = filt("summer_veg", "causal_same_season", "sd_nagao")
    pts_ku = filt("summer_veg", "causal_same_season", "log_kuwahara")
    ms = [int(p["m_window"]) for p in pts_sd]
    ax.plot(ms, [float(p["fire_cnr_vh"]) for p in pts_sd], "o-", lw=2.4, color="#1e88e5", label="Fire CNR (SD-Nagao)", zorder=4)
    ax.plot([int(p["m_window"]) for p in pts_ku], [float(p["fire_cnr_vh"]) for p in pts_ku], "s-", lw=2.2, color="#43a047", label="Fire CNR (Kuwahara)", zorder=4)
    raw_sum = filt("summer_veg", "single_raw", "single_raw")
    if raw_sum:
        ax.axhline(float(raw_sum[0]["fire_cnr_vh"]), color="#757575", ls=":", lw=1.4, label=f"Сырой кадр (CNR={float(raw_sum[0]['fire_cnr_vh']):.2f})")

    ax_r = ax.twinx()
    ms_th = [int(r["M_frames"]) for r in th_rows if 2 <= int(r["M_frames"]) <= 11]
    sh_th = [float(r["denom_noise_share_LOO_pct"]) for r in th_rows if 2 <= int(r["M_frames"]) <= 11]
    ax_r.plot(ms_th, sh_th, "d--", lw=2.0, color="#e53935", alpha=0.85, label="Шум знаменателя ψ₁(Ls)/ψ₁(L) %")
    ax_r.axhline(15.0, color="#43a047", ls=":", lw=1.3)
    ax_r.text(8.5, 22.5, "Порог <15% (M>=8)", fontsize=9, fontweight="bold", color="#2e7d32", path_effects=STROKE_W)
    for m_pt, sh_pt in [(2, 100.0), (3, 47.4), (5, 23.0), (8, 12.9), (11, 9.0)]:
        rr = [r for r in th_rows if int(r["M_frames"]) == m_pt]
        if rr:
            val = float(rr[0]["denom_noise_share_LOO_pct"])
            dy = 5.5 if m_pt not in (2, 8) else (-11.0 if m_pt == 2 else -8.5)
            ax_r.text(m_pt, val + dy, f"{val:.0f}%", ha="center", fontsize=8.8, fontweight="bold", color="#b71c1c", path_effects=STROKE_W)

    ax.set_xlabel("M кадров (верх: дни при 12д / 6д орбите)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Контраст обнаружения гари Fire CNR (выше = лучше)", fontsize=10.5, fontweight="bold", color="#1e88e5")
    ax_r.set_ylabel("Доля шума знаменателя s(p) в LOO (%)", fontsize=10.5, fontweight="bold", color="#c62828")
    ax.set_ylim(0.70, 1.68)
    ax_r.set_ylim(0, 112)
    ax.set_title("C. Насыщение контраста гари и падение шума знаменателя", fontsize=12, fontweight="bold")
    ax.set_xticks([2, 3, 4, 5, 6, 8, 10, 11])
    ax.set_xticklabels(["M=2\n12/6д", "M=3\n24/12д", "M=4\n36/18д", "M=5\n48/24д", "M=6\n60/30д", "M=8\n84/42д", "M=10\n108/54д", "M=11\n120/60д"], fontsize=8.5, fontweight="bold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.2, loc="center right")

    # --- Panel D: Cold-start strategies bar comparison (Summer 2024 Day 1–2) ---
    ax = axes[1, 1]
    strat_specs = [
        ("Сырой\nM=1", "single_raw", "single_raw", 1, "#9e9e9e"),
        ("TAU-P\nM=1", "single_tau_p", "single_tau_p", 1, "#d81b60"),
        ("SD-Nagao\nM=2", "causal_same_season", "sd_nagao", 2, "#fb8c00"),
        ("M=2 +\nblend 0.2", "short_blend_super_020", "sd_nagao", 2, "#fdd835"),
        ("ОШИБКА\n+зима M=6", "mix_prev_season_M6_loo", "sd_nagao", 6, "#e53935"),
        ("Кросс-год\n2023+BWAM", "cross_year_2023_bwam", "sd_nagao", None, "#2e7d32"),
        ("Полные\nM=11", "causal_same_season", "sd_nagao", 11, "#1e88e5"),
    ]
    labels_d, cnrs_d, biases_d, cols_d = [], [], [], []
    for lbl, st, dn, mw, col in strat_specs:
        cand = [r for r in rows if r["season"] == "summer_veg" and r["strategy"] == st and r["denoiser"] == dn and (mw is None or int(r["m_window"]) == mw)]
        if cand:
            labels_d.append(lbl)
            cnrs_d.append(float(cand[0]["fire_cnr_vh"]))
            biases_d.append(abs(float(cand[0]["bias_vh_db"])))
            cols_d.append(col)

    xs = np.arange(len(labels_d))
    bars = ax.bar(xs, cnrs_d, width=0.58, color=cols_d, edgecolor="#111111", linewidth=1.0, zorder=3)
    for bar, cnr, bvh in zip(bars, cnrs_d, biases_d):
        ax.text(bar.get_x() + bar.get_width() / 2, cnr + 0.03, f"CNR {cnr:.2f}\n|B|={bvh:.2f}дБ",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#111111", path_effects=STROKE_W)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels_d, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Fire CNR VH (выше = лучше детекция гари)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0.0, max(cnrs_d) * 1.28)
    ax.set_title("D. Стратегии старта лета 2024: кросс-год 2023 решает холодный старт", fontsize=11.5, fontweight="bold")

    fig.tight_layout()
    out_p = os.path.join(RES_DIR, "fig1_season_coldstart_curves.png")
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print("[OK]", out_p)


def make_fig2_coldstart_crops() -> None:
    z = np.load(os.path.join(DATA_DIR, "coldstart_crops_cache.npz"))
    rows = list(csv.DictReader(open(os.path.join(RES_DIR, "season_coldstart_metrics.csv"), encoding="utf-8-sig")))

    def lookup(strategy: str, denoiser: str, m_win: int | None):
        c = [r for r in rows if r["season"] == "summer_veg" and r["strategy"] == strategy and r["denoiser"] == denoiser and (m_win is None or int(r["m_window"]) == m_win)]
        return c[0] if c else None

    burn = z["burn_mask"].astype(bool)
    h, w = burn.shape
    c0, c1 = h // 2 - 120, h // 2 + 120
    burn_c = burn[c0:c1, c0:c1]

    panels = [
        ("1. Сырой кадр (M=1, день 0)", "raw_summer_vh_fire", lookup("single_raw", "single_raw", 1)),
        ("2. Фоллбэк: 23. TAU-P (M=1)", "summer_single_tau_p", lookup("single_tau_p", "single_tau_p", 1)),
        ("3. RABASAR M=2 (12 дн.)", "summer_sdnagao_M2", lookup("causal_same_season", "sd_nagao", 2)),
        ("4. RABASAR M=3 (24 дн.)", "summer_sdnagao_M3", lookup("causal_same_season", "sd_nagao", 3)),
        ("5. RABASAR M=5 (48 дн.)", "summer_sdnagao_M5", lookup("causal_same_season", "sd_nagao", 5)),
        ("6. Полные обороты M=11 (120 дн.)", "summer_sdnagao_M11", lookup("causal_same_season", "sd_nagao", 11)),
        ("7. ОШИБКА: лето + зима (M=6)", "summer_mix_prev_winter", lookup("mix_prev_season_M6_loo", "sd_nagao", 6)),
        ("8. КРОСС-ГОД 2023 + BWAM (день 1!)", "summer_cross_year_2023_bwam", lookup("cross_year_2023_bwam", "sd_nagao", None)),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17.2, 9.8), dpi=160)
    fig.patch.set_facecolor("#121217")
    for ax, (title, key, m) in zip(axes.ravel(), panels):
        arr = z[key][c0:c1, c0:c1]
        db = 10.0 * np.log10(np.maximum(arr, 1e-6))
        ax.imshow(db, cmap="gray", vmin=-22.0, vmax=-10.0, interpolation="nearest")
        if key == "raw_summer_vh_fire":
            ax.contour(burn_c.astype(float), levels=[0.5], colors=["#ffea00"], linewidths=1.3, linestyles="--")
        ax.set_xticks([])
        ax.set_yticks([])
        border_col = "#e53935" if "ОШИБКА" in title else ("#00e676" if "КРОСС-ГОД" in title or "Полные" in title else "#455a64")
        for sp in ax.spines.values():
            sp.set_edgecolor(border_col)
            sp.set_linewidth(2.4)
        ax.set_title(title, fontsize=10.6, fontweight="bold", color="#ffffff", pad=7)
        if m:
            badge = (
                f"ENL {float(m['enl']):.1f} | CNR {float(m['fire_cnr_vh']):.2f}\n"
                f"Edge {float(m['fire_edge_vh_db']):+.2f} дБ | BiasVH {float(m['bias_vh_db']):+.2f}"
            )
            ax.text(
                6, 232, badge, fontsize=8.4, fontweight="bold", color="#ffffff", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#000000", alpha=0.82, edgecolor=border_col, lw=1.2),
            )

    fig.suptitle("Холодный старт лета 2024 на полигоне forest (VH + свежая гарь −2.89 дБ, 240×240 px = 2.4×2.4 км)",
                 fontsize=13.5, fontweight="bold", color="#ffffff", y=0.98)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.915, bottom=0.02, wspace=0.06, hspace=0.16)
    out_p = os.path.join(RES_DIR, "fig2_coldstart_crops_comparison.png")
    fig.savefig(out_p, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("[OK]", out_p)


def make_fig3_seasonal_strips() -> None:
    z = np.load(os.path.join(DATA_DIR, "forest_s1_rtc_2023_2024_orbit65.npz"), allow_pickle=True)
    dates = [str(d) for d in z["dates"]]
    vv_all = z["vv"]
    vh_all = z["vh"]
    tl = list(csv.DictReader(open(os.path.join(RES_DIR, "season_timeline_2023_2024.csv"), encoding="utf-8-sig")))
    by_date = {r["date"]: r for r in tl}

    # Центральный репрезентативный кусок 460×460 (4.6×4.6 км — хорошо видны лес, вырубки, поля, дороги)
    h, w = vv_all.shape[1], vv_all.shape[2]
    y0, x0 = (h - 460) // 2, (w - 460) // 2

    strips = [
        (
            "fig3a_frames_winter_snow.png",
            "Зима 2024 (устойчивый снег + промерзание): все 8 пролётов орбиты 65 DESC (един. шкала RGB: VV / VH / VH-VV)",
            [i for i, d in enumerate(dates) if d.startswith("2024") and by_date[d]["season_ref"] == "winter_snow"],
            (2, 4),
        ),
        (
            "fig3b_frames_spring_transition.png",
            "Весенний переход 2024 (последний снег → сход снега → «голые палки» → смыкание листвы): 5 пролётов подряд",
            [i for i, d in enumerate(dates) if d in ("2024-03-15", "2024-03-27", "2024-04-08", "2024-04-20", "2024-05-14")],
            (1, 5),
        ),
        (
            "fig3c_frames_summer_veg.png",
            "Лето 2024 (вегетация, полные кроны): все 12 пролётов подряд (обратите внимание на аномальный заморозок 2024-09-23!)",
            [i for i, d in enumerate(dates) if d.startswith("2024") and by_date[d]["season_ref"] == "summer_veg"],
            (3, 4),
        ),
        (
            "fig3d_frames_autumn_senescence.png",
            "Осень 2024 (листопад → «голые палки» → начало промерзания 16 дек): все 7 пролётов подряд",
            [i for i, d in enumerate(dates) if d.startswith("2024") and by_date[d]["season_ref"] == "autumn_bare"],
            (2, 4),
        ),
    ]

    for fname, suptitle, idxs, (nrows, ncols) in strips:
        # Медианный VH внутри этого листа для подсветки аномальных кадров
        vh_med_strip = float(np.median([float(by_date[dates[i]]["vh_med_db"]) for i in idxs]))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.4 * nrows + 0.7), dpi=145)
        fig.patch.set_facecolor("#111318")
        axes_flat = np.atleast_1d(axes).ravel()

        for slot, ax in enumerate(axes_flat):
            if slot >= len(idxs):
                ax.set_facecolor("#111318")
                ax.axis("off")
                if fname == "fig3d_frames_autumn_senescence.png":
                    # В пустой 8-й ячейке пишем цветовую легенду для всех 4 листов!
                    legend_txt = (
                        "Единая шкала SAR RGB:\n"
                        "• R = VV (−16 .. −4 дБ)\n"
                        "• G = VH (−22 .. −10 дБ)\n"
                        "• B = VH/VV (−8.0 .. −3.5 дБ)\n\n"
                        "Как читать цвет:\n"
                        "• Красноватый/тёмный = снег/мороз\n"
                        "• Голубоватый = голые палки (RVI>0.94)\n"
                        "• Ровный жёлто-зелёный = кроны\n"
                        "• Красная рамка = аномалия ΔVH>1.8дБ"
                    )
                    ax.text(0.06, 0.50, legend_txt, va="center", ha="left", fontsize=9.8, fontweight="bold",
                            color="#e0e0e8", bbox=dict(boxstyle="round,pad=0.6", facecolor="#1c1f29", edgecolor="#5c6bc0", lw=1.4))
                continue

            i = idxs[slot]
            d = dates[i]
            r = by_date[d]
            rgb = sar_false_color_rgb(vv_all[i, y0:y0 + 460, x0:x0 + 460], vh_all[i, y0:y0 + 460, x0:x0 + 460])
            ax.imshow(rgb, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])

            d_vh = float(r["vh_med_db"]) - vh_med_strip
            is_anom = (r["sar_only_auto"] == "weather_anomaly_drop")
            tag_border = "#ff1744" if is_anom else ("#00e676" if r["season_ref"] == "summer_veg" else ("#29b6f6" if r["season_ref"] == "winter_snow" else "#ffa726"))
            for sp in ax.spines.values():
                sp.set_edgecolor(tag_border)
                sp.set_linewidth(3.0 if is_anom else 1.8)

            s2_str = f"NDVI={float(r['s2_ndvi_med']):.2f} Snow={float(r['s2_snow_scl_frac'])*100:.0f}%" if r["s2_available_15d"] == "True" else "S2: ОБЛАКА"
            step_lbl = f"#{slot + 1} | {d} (DOY {r['doy']})"
            if is_anom:
                step_lbl += " [АНОМАЛИЯ!]"
            ax.set_title(step_lbl, fontsize=10.0, fontweight="bold", color="#ff8a80" if is_anom else "#ffffff", pad=5)

            info = (
                f"VV {float(r['vv_med_db']):.1f} | VH {float(r['vh_med_db']):.1f} ({d_vh:+.1f}дБ)\n"
                f"VH/VV {float(r['vh_vv_db']):.2f} | RVI {float(r['rvi_med']):.2f} | {s2_str}"
            )
            ax.text(
                8, 450, info, fontsize=8.0, fontweight="bold", color="#ffffff", va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#000000", alpha=0.80, edgecolor=tag_border, lw=1.1),
            )

        fig.suptitle(suptitle, fontsize=12.8, fontweight="bold", color="#ffffff", y=0.985)
        fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
        out_p = os.path.join(RES_DIR, fname)
        fig.savefig(out_p, dpi=145, facecolor=fig.get_facecolor())
        plt.close(fig)
        print("[OK]", out_p)


def make_fig4_2023_vs_2024_phenology() -> None:
    tl = list(csv.DictReader(open(os.path.join(RES_DIR, "season_timeline_2023_2024.csv"), encoding="utf-8-sig")))
    s2 = list(csv.DictReader(open(os.path.join(DATA_DIR, "forest_s2_phenology_2023_2024.csv"), encoding="utf-8-sig")))

    tl23 = [r for r in tl if int(r["year"]) == 2023]
    tl24 = [r for r in tl if int(r["year"]) == 2024]
    s2_23 = [r for r in s2 if int(r["year"]) == 2023]
    s2_24 = [r for r in s2 if int(r["year"]) == 2024]

    fig, axes = plt.subplots(3, 1, figsize=(16.0, 11.8), dpi=160, sharex=True)
    fig.patch.set_facecolor("#f8f9fa")
    for ax in axes:
        ax.set_facecolor("#ffffff")
        ax.grid(True, linestyle="--", alpha=0.35, color="#888888")

    # 1. SAR VH/VV (дБ) 2023 vs 2024 + пороги SAR-only детектора
    ax = axes[0]
    ax.axhspan(-7.5, -5.85, color="#29b6f6", alpha=0.10)
    ax.axhspan(-5.85, -5.18, color="#43a047", alpha=0.09)
    ax.axhspan(-5.18, -4.4, color="#fb8c00", alpha=0.10)
    ax.axhline(-5.85, color="#0277bd", ls="--", lw=1.4)
    ax.axhline(-5.18, color="#e65100", ls="--", lw=1.4)

    ax.plot([int(r["doy"]) for r in tl23], [float(r["vh_vv_db"]) for r in tl23], "o-", lw=2.3, color="#1565c0", label="2023 Sentinel-1 VH/VV (дБ)", zorder=4)
    ax.plot([int(r["doy"]) for r in tl24], [float(r["vh_vv_db"]) for r in tl24], "s-", lw=2.3, color="#ef6c00", label="2024 Sentinel-1 VH/VV (дБ)", zorder=4)

    ax.text(12, -7.28, "Снег / промерзание (< −5.85 дБ)", fontsize=9.5, fontweight="bold", color="#01579b", path_effects=STROKE_W)
    ax.text(158, -5.75, "Плато вегетации / кроны (−5.85 .. −5.18 дБ)", fontsize=9.5, fontweight="bold", color="#1b5e20", path_effects=STROKE_W)
    ax.text(142, -4.68, "«Голые палки» без снега (> −5.18 дБ)", fontsize=9.5, fontweight="bold", color="#bf360c", path_effects=STROKE_W)

    # Аннотации межгодовых сдвигов
    ax.annotate("Весна 2024 позже\nпо сходу снега (+10–12 дн.)", xy=(99, -5.13), xytext=(110, -6.55),
                fontsize=8.8, fontweight="bold", color="#e65100", path_effects=STROKE_W,
                arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.3))
    ax.annotate("Зима 2024 позже\nна >25 дней!", xy=(344, -6.40), xytext=(275, -6.85),
                fontsize=9.0, fontweight="bold", color="#1565c0", path_effects=STROKE_W,
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.3))

    acc_pct = 100.0 * sum(1 for r in tl if r["sar_only_match"] == "True") / max(len(tl), 1)
    ax.set_ylabel("SAR VH/VV (дБ)", fontsize=11, fontweight="bold")
    ax.set_ylim(-7.45, -4.45)
    ax.set_title(f"A. Всепогодный SAR-индикатор границ сезонов (VH/VV, 2023 vs 2024 — точность {acc_pct:.1f}% без календаря)", fontsize=11.8, fontweight="bold")
    ax.legend(loc="lower center", ncol=2, fontsize=9.5)

    # 2. SAR VH (дБ) — видны аномальные однодневные провалы (заморозок / сухость)
    ax = axes[1]
    ax.plot([int(r["doy"]) for r in tl23], [float(r["vh_med_db"]) for r in tl23], "o-", lw=2.2, color="#1565c0", label="2023 VH (дБ)")
    ax.plot([int(r["doy"]) for r in tl24], [float(r["vh_med_db"]) for r in tl24], "s-", lw=2.2, color="#ef6c00", label="2024 VH (дБ)")

    ax.annotate("Аномалия 2024-09-23\n(−3.0 дБ за 1 кадр, NDVI=0.74!)", xy=(267, -17.70), xytext=(205, -17.95),
                fontsize=8.8, fontweight="bold", color="#c62828", path_effects=STROKE_W,
                arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.3))
    ax.annotate("Аномалия 2023-10-11\n(−2.2 дБ)", xy=(284, -17.28), xytext=(298, -17.75),
                fontsize=8.8, fontweight="bold", color="#1565c0", path_effects=STROKE_W,
                arrowprops=dict(arrowstyle="->", color="#1565c0", lw=1.2))
    ax.set_ylabel("SAR VH (дБ)", fontsize=11, fontweight="bold")
    ax.set_ylim(-18.3, -12.9)
    ax.set_title("B. Абсолютный уровень VH (дБ): одиночные погодные провалы требуют гистерезиса 2+ кадров", fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=9.5)

    # 3. Оптика Sentinel-2 (NDVI + доля снега) + слепые окна облачности 2024
    ax = axes[2]
    ax.axvspan(17, 67, color="#757575", alpha=0.16, hatch="///", label="Слепые окна облачности S2 в 2024 (50д / 35д / 59д)")
    ax.axvspan(87, 122, color="#757575", alpha=0.16, hatch="///")
    ax.axvspan(307, 365, color="#757575", alpha=0.16, hatch="///")

    ax.plot([int(r["doy"]) for r in s2_23], [float(r["ndvi_med"]) for r in s2_23], "o-", lw=2.0, color="#1565c0", label="2023 S2 NDVI")
    ax.plot([int(r["doy"]) for r in s2_24], [float(r["ndvi_med"]) for r in s2_24], "s-", lw=2.0, color="#ef6c00", label="2024 S2 NDVI")
    ax.plot([int(r["doy"]) for r in s2_24], [float(r["snow_scl_frac"]) for r in s2_24], "^--", lw=1.6, color="#00acc1", label="2024 S2 Доля снега (SCL)")

    ax.text(104, 0.83, "35 дней облаков:\nS2 проспал сход снега\nи голые палки!", ha="center", fontsize=8.6, fontweight="bold", color="#37474f", path_effects=STROKE_W)
    ax.text(336, 0.55, "59 дней облаков:\nS2 проспал зиму!", ha="center", fontsize=8.8, fontweight="bold", color="#37474f", path_effects=STROKE_W)
    ax.annotate("Весна 2024: NDVI=0.72\nуже 1 мая (~15д раньше 2023)", xy=(122, 0.719), xytext=(142, 0.28),
                fontsize=8.8, fontweight="bold", color="#e65100", path_effects=STROKE_W,
                arrowprops=dict(arrowstyle="->", color="#e65100", lw=1.3))

    ax.set_xlabel("День года (DOY: 1=янв, 91=апр, 152=июн, 244=сен, 305=ноя)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Индекс (NDVI / доля снега)", fontsize=11, fontweight="bold")
    ax.set_xlim(1, 365)
    ax.set_ylim(-0.04, 1.02)
    ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    ax.set_xticklabels(["Янв\n1", "Фев\n32", "Мар\n60", "Апр\n91", "Май\n121", "Июн\n152", "Июл\n182", "Авг\n213", "Сен\n244", "Окт\n274", "Ноя\n305", "Дек\n335"], fontsize=9.2, fontweight="bold")
    ax.set_title("C. Опорная оптика Sentinel-2 (2023 vs 2024): точная вегетация летом, но 35–59 дней слепых зон в переходах", fontsize=12, fontweight="bold")
    ax.legend(loc="center", bbox_to_anchor=(0.56, 0.16), ncol=2, fontsize=8.6)

    fig.tight_layout()
    out_p = os.path.join(RES_DIR, "fig4_2023_vs_2024_phenology_and_detection.png")
    fig.savefig(out_p, dpi=160)
    plt.close(fig)
    print("[OK]", out_p)


def main() -> None:
    make_fig1_coldstart_curves()
    make_fig2_coldstart_crops()
    make_fig3_seasonal_strips()
    make_fig4_2023_vs_2024_phenology()


if __name__ == "__main__":
    main()
