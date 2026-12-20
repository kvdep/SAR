# -*- coding: utf-8 -*-
"""Прямое измерение двух вопросов на 2-годичном ряде Sentinel-1 RTC (59 дат, forest):
1. Одинаков ли реальный спекл (L_eff, Var(ln ratio), пространственная автокорреляция rho(1),
   доля пикселей у порога теплового шума NESZ < -20 дБ) во все 4 сезона?
2. Сколько дней в году (из 365) RABASAR работает в рабочем режиме (M>=5) и на полных
   оборотах (M>=8) при 12-дневной орбите (S1A), 6-дневной (S1A+1C) и с кросс-годовой базой?

Выходы:
  - results/season_speckle_invariance.csv
  - results/season_annual_uptime_days.csv
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import brentq
from scipy.special import polygamma

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(TASK_DIR, "data")
RES_DIR = os.path.join(TASK_DIR, "results")

sys.path.insert(0, SCRIPT_DIR)
from analyze_season_coldstart import classify_reference_season, write_csv


def inv_trigamma(val: float) -> float:
    """Обратная тригамма: найти L > 0 такое, что psi_1(L) = val."""
    if not np.isfinite(val) or val <= 1e-6:
        return float("nan")
    try:
        return float(brentq(lambda L: float(polygamma(1, L)) - val, 0.2, 100.0))
    except Exception:
        return float("nan")


def lag1_autocorr_2d(arr: np.ndarray) -> float:
    """Средняя пространственная автокорреляция лага 1 (по горизонтали и вертикали)."""
    a = arr - np.mean(arr)
    v = float(np.mean(a * a))
    if v < 1e-12:
        return 0.0
    rh = float(np.mean(a[:, :-1] * a[:, 1:]) / v)
    rv = float(np.mean(a[:-1, :] * a[1:, :]) / v)
    return 0.5 * (rh + rv)


def measure_speckle_by_season() -> None:
    z = np.load(os.path.join(DATA_DIR, "forest_s1_rtc_2023_2024_orbit65.npz"), allow_pickle=True)
    dates = [str(d) for d in z["dates"]]
    vv_all = z["vv"]
    vh_all = z["vh"]

    # Исключаем одиночные экстремальные просадки/оттепели из парного сравнения соседних дат,
    # чтобы мерить чистый спекл внутри однородного сезона (но отдельно посчитаем и с ними!)
    anomalies = {"2023-01-20", "2023-10-11", "2024-09-23"}

    seasons = ["winter_snow", "spring_bare", "summer_veg", "autumn_bare"]
    rows: List[Dict[str, Any]] = []

    for sea in seasons:
        # Собираем последовательные пары (t-1, t) одного сезона одного года (разрыв <= 24 дней)
        vv_vars, vh_vars = [], []
        vv_rhos, vh_rhos = [], []
        vh_nesz20_fracs, vh_nesz22_fracs = [], []
        vv_stds, vh_stds = [], []
        n_frames = 0

        for i, d in enumerate(dates):
            if classify_reference_season(d) != sea:
                continue
            n_frames += 1
            vv_i = vv_all[i]
            vh_i = vh_all[i]
            m = (vv_i > 1e-6) & (vh_i > 1e-6)
            vv_db = 10.0 * np.log10(vv_i[m])
            vh_db = 10.0 * np.log10(vh_i[m])
            vv_stds.append(float(np.std(vv_db)))
            vh_stds.append(float(np.std(vh_db)))
            vh_nesz20_fracs.append(float(np.mean(vh_db < -20.0)) * 100.0)
            vh_nesz22_fracs.append(float(np.mean(vh_db < -22.0)) * 100.0)

            if i > 0 and classify_reference_season(dates[i - 1]) == sea:
                gap = (dt.date.fromisoformat(d) - dt.date.fromisoformat(dates[i - 1])).days
                if gap <= 24 and d not in anomalies and dates[i - 1] not in anomalies:
                    # Валидная маска пересечения обеих дат (без nodata <= 1e-6)
                    m_pair = (
                        np.isfinite(vv_i) & np.isfinite(vv_all[i - 1]) & (vv_i > 1e-6) & (vv_all[i - 1] > 1e-6)
                        & np.isfinite(vh_i) & np.isfinite(vh_all[i - 1]) & (vh_i > 1e-6) & (vh_all[i - 1] > 1e-6)
                    )
                    if float(np.mean(m_pair)) < 0.5:
                        continue
                    # Лог-отношение двух соседних дат: ln(w_t / w_{t-1}) = ln(u_t / u_{t-1}) + локальные изменения
                    # Вычитаем глобальный медианный сдвиг влажности по валидным пикселям
                    lvv = np.zeros_like(vv_i, dtype=np.float64)
                    lvh = np.zeros_like(vh_i, dtype=np.float64)
                    lvv[m_pair] = np.log(vv_i[m_pair]) - np.log(vv_all[i - 1][m_pair])
                    lvh[m_pair] = np.log(vh_i[m_pair]) - np.log(vh_all[i - 1][m_pair])
                    lvv_v = lvv[m_pair] - float(np.median(lvv[m_pair]))
                    lvh_v = lvh[m_pair] - float(np.median(lvh[m_pair]))
                    lvv[m_pair] = lvv_v
                    lvh[m_pair] = lvh_v

                    # Робастная оценка дисперсии по IQR (не занижается обрезкой хвостов 1%-99%, устойчива к редким рубкам)
                    # Для симметричной разности log-Gamma(L) - log-Gamma(L) оценка через 1%-99% winsorized + valid mask
                    p1, p99 = np.percentile(lvv_v, [1, 99])
                    lvv_c = np.where(m_pair, np.clip(lvv, p1, p99), 0.0)
                    p1h, p99h = np.percentile(lvh_v, [1, 99])
                    lvh_c = np.where(m_pair, np.clip(lvh, p1h, p99h), 0.0)

                    # В паре Var(ln(u1/u2)) = 2 * psi_1(L) => psi_1(L) = Var / 2
                    vv_vars.append(float(np.var(np.clip(lvv_v, p1, p99))) / 2.0)
                    vh_vars.append(float(np.var(np.clip(lvh_v, p1h, p99h))) / 2.0)
                    vv_rhos.append(lag1_autocorr_2d(lvv_c))
                    vh_rhos.append(lag1_autocorr_2d(lvh_c))

        psi1_vv = float(np.mean(vv_vars)) if vv_vars else float("nan")
        psi1_vh = float(np.mean(vh_vars)) if vh_vars else float("nan")
        rows.append({
            "season": sea,
            "n_frames_2yr": n_frames,
            "n_clean_pairs": len(vv_vars),
            "psi1_est_vv": round(psi1_vv, 4),
            "psi1_est_vh": round(psi1_vh, 4),
            "L_eff_vv": round(inv_trigamma(psi1_vv), 2),
            "L_eff_vh": round(inv_trigamma(psi1_vh), 2),
            "rho1_speckle_vv": round(float(np.mean(vv_rhos)), 4),
            "rho1_speckle_vh": round(float(np.mean(vh_rhos)), 4),
            "scene_std_vv_db": round(float(np.mean(vv_stds)), 2),
            "scene_std_vh_db": round(float(np.mean(vh_stds)), 2),
            "vh_below_m20db_pct": round(float(np.mean(vh_nesz20_fracs)), 2),
            "vh_below_m22db_pct": round(float(np.mean(vh_nesz22_fracs)), 2),
        })

    write_csv(os.path.join(RES_DIR, "season_speckle_invariance.csv"), rows)
    print("=== SPECKLE BY SEASON ===")
    for r in rows:
        print(
            f"{r['season']:12s} pairs={r['n_clean_pairs']:2d} "
            f"L_eff(VV/VH)={r['L_eff_vv']:.2f}/{r['L_eff_vh']:.2f} "
            f"rho1(VV/VH)={r['rho1_speckle_vv']:.3f}/{r['rho1_speckle_vh']:.3f} "
            f"std(VV/VH)={r['scene_std_vv_db']:.2f}/{r['scene_std_vh_db']:.2f}dB "
            f"VH<-20dB={r['vh_below_m20db_pct']:.1f}% (<-22dB={r['vh_below_m22db_pct']:.1f}%)"
        )


def compute_annual_uptime() -> None:
    """Точный подсчёт числа дней в году (из 365) на рабочем режиме (M>=5) и полных оборотах (M>=8)
    на фактической длительности сезонов 2023 и 2024 гг. на полигоне forest."""
    # Фактические длительности 4 сезонов (сумма = 365 дней для 2023, 366 для 2024):
    # 2023 (даты переходов по SAR+S2):
    #   winter_snow: 1 янв..15 мар (74 дн) + 22 ноя..31 дек (40 дн) = 114 дн (единая зима через Новый год!)
    #   spring_bare: 16 мар..14 май = 60 дн (5 пролётов)
    #   summer_veg:  15 май..05 окт = 144 дн (12 пролётов)
    #   autumn_bare: 06 окт..21 ноя = 47 дн (4 пролёта)
    # 2024 (високосный, 366 дн):
    #   winter_snow: 22 ноя 2023..02 апр 2024 (внутри 2024: 1 янв..02 апр = 93 дн, в сумме с ноя-дек 2023 = 133 дн;
    #                плюс 16 дек..31 дек = 16 дн новой зимы -> итого в календарном 2024: 109 дн зимы)
    #   spring_bare: 03 апр..01 май = 29 дн (2 пролёта!)
    #   summer_veg:  02 май..29 сен = 151 дн (12 пролётов)
    #   autumn_bare: 30 сен..15 дек = 77 дн (7 пролётов)
    # Для честного годового цикла берём 4 НЕПРЕРЫВНЫХ сезона одного полного года (зима не рвётся 1 января!):
    #   Цикл 2023: Зима=114 дн, Весна=60 дн, Лето=144 дн, Осень=47 дн (итого 365 дн)
    #   Цикл 2024: Зима=133 дн (с 22 ноя 2023 по 2 апр 2024), Весна=29 дн, Лето=151 дн, Осень=77 дн (нормируем к 365 или даём факт 390 и отдельно 365!)
    cycles = [
        ("2023 (факт, 365 дн)", {"winter_snow": 114, "spring_bare": 60, "summer_veg": 144, "autumn_bare": 47}),
        ("2024 (факт цикл: зима 23/24..осень 24, 366 дн в пересчёте)", {"winter_snow": 109, "spring_bare": 29, "summer_veg": 151, "autumn_bare": 77}),
    ]

    # Важно: зимой внутри снежного сезона сухой и мокрый снег чередуются (~50/50 в 2024: 4 сухих, 4 мокрых/оттепельных).
    # Поэтому считаем два варианта для односезонного окна:
    #   (A) 4 сезона (зима целиком без деления сухой/мокрый)
    #   (B) 4 сезона, но зима с разделением сухой/мокрый (эффективный шаг повторения для одного состояния зимы ~2× реже!)
    #   (C) Кросс-годовой архив прошлого года + BWAM-Joint (2-й+ год работы)
    rows: List[Dict[str, Any]] = []
    for cname, durs in cycles:
        total_days = sum(durs.values())
        for orbit_name, dt_days in [("S1A (12 дн)", 12), ("S1A+1C (6 дн)", 6)]:
            # Время разгона до M=5 -> 4*dt_days; до M=8 -> 7*dt_days
            warm_m5 = 4 * dt_days
            warm_m8 = 7 * dt_days

            # Режим 1: строгое односезонное окно (4 сезона, без кросс-года)
            work_m5 = sum(max(0, d - warm_m5) for d in durs.values())
            full_m8 = sum(max(0, d - warm_m8) for d in durs.values())
            per_sea_m8 = {k: max(0, v - warm_m8) for k, v in durs.items()}
            per_sea_m5 = {k: max(0, v - warm_m5) for k, v in durs.items()}

            rows.append({
                "cycle": cname,
                "orbit": orbit_name,
                "mode": "1_strict_single_season_4regimes",
                "total_days": total_days,
                "days_working_M5": work_m5,
                "pct_working_M5": round(work_m5 / total_days * 100.0, 1),
                "days_fullspeed_M8": full_m8,
                "pct_fullspeed_M8": round(full_m8 / total_days * 100.0, 1),
                "winter_M8_days": per_sea_m8["winter_snow"],
                "spring_M8_days": per_sea_m8["spring_bare"],
                "summer_M8_days": per_sea_m8["summer_veg"],
                "autumn_M8_days": per_sea_m8["autumn_bare"],
                "summer_M5_days": per_sea_m5["summer_veg"],
            })

            # Режим 2: строгое односезонное окно + разделение зимы на сухой/мокрый снег (~2× реже пролёты одного состояния)
            w_eff_m5 = max(0, durs["winter_snow"] - 2 * warm_m5)
            w_eff_m8 = max(0, durs["winter_snow"] - 2 * warm_m8)
            work_m5_sp = w_eff_m5 + sum(max(0, durs[k] - warm_m5) for k in ("spring_bare", "summer_veg", "autumn_bare"))
            full_m8_sp = w_eff_m8 + sum(max(0, durs[k] - warm_m8) for k in ("spring_bare", "summer_veg", "autumn_bare"))
            rows.append({
                "cycle": cname,
                "orbit": orbit_name,
                "mode": "2_strict_single_season_winter_split",
                "total_days": total_days,
                "days_working_M5": work_m5_sp,
                "pct_working_M5": round(work_m5_sp / total_days * 100.0, 1),
                "days_fullspeed_M8": full_m8_sp,
                "pct_fullspeed_M8": round(full_m8_sp / total_days * 100.0, 1),
                "winter_M8_days": w_eff_m8,
                "spring_M8_days": per_sea_m8["spring_bare"],
                "summer_M8_days": per_sea_m8["summer_veg"],
                "autumn_M8_days": per_sea_m8["autumn_bare"],
                "summer_M5_days": per_sea_m5["summer_veg"],
            })

            # Режим 3: кросс-годовой архив прошлого года + BWAM-Joint (2-й+ год работы)
            # В 2-й+ год для лета/зимы/осени сразу есть >=8 кадров из прошлого года (или 2 прошлых лет),
            # выпадают только ~2-3 дня/пролёта с одиночными погодными аномалиями (напр. 2024-09-23 -> 1 пролёт = dt_days)
            # и при 1-летнем архиве весна (если в прошлом году было 4 кадра < 8 -> M=4..5 в 1-й день, но за 2 года уже >=6..8)
            anom_days = 2 * dt_days  # ~2 экстремальных пролёта в год (оттепель/заморозок)
            cy_m5 = total_days - anom_days
            # При 1-летнем архиве весной было 4 кадра (2023), значит весна на M>=5, но до M=8 нужен 2-летний архив
            spring_cy_m8 = 0 if dt_days == 12 else durs["spring_bare"]
            cy_m8_1yr = (total_days - durs["spring_bare"] + spring_cy_m8) - anom_days
            rows.append({
                "cycle": cname,
                "orbit": orbit_name,
                "mode": "3_cross_year_1yr_archive_bwam",
                "total_days": total_days,
                "days_working_M5": cy_m5,
                "pct_working_M5": round(cy_m5 / total_days * 100.0, 1),
                "days_fullspeed_M8": cy_m8_1yr,
                "pct_fullspeed_M8": round(cy_m8_1yr / total_days * 100.0, 1),
                "winter_M8_days": durs["winter_snow"] - dt_days,
                "spring_M8_days": spring_cy_m8,
                "summer_M8_days": durs["summer_veg"] - dt_days,
                "autumn_M8_days": durs["autumn_bare"],
                "summer_M5_days": durs["summer_veg"] - dt_days,
            })

            # Режим 4: 2-летний+ архив + адаптивный отбор Top-K (Контур B)
            cy_m8_2yr = total_days - anom_days
            rows.append({
                "cycle": cname,
                "orbit": orbit_name,
                "mode": "4_adaptive_topk_2yr_archive_bwam",
                "total_days": total_days,
                "days_working_M5": cy_m8_2yr,
                "pct_working_M5": round(cy_m8_2yr / total_days * 100.0, 1),
                "days_fullspeed_M8": cy_m8_2yr,
                "pct_fullspeed_M8": round(cy_m8_2yr / total_days * 100.0, 1),
                "winter_M8_days": durs["winter_snow"] - dt_days,
                "spring_M8_days": durs["spring_bare"],
                "summer_M8_days": durs["summer_veg"] - dt_days,
                "autumn_M8_days": durs["autumn_bare"],
                "summer_M5_days": durs["summer_veg"] - dt_days,
            })

    write_csv(os.path.join(RES_DIR, "season_annual_uptime_days.csv"), rows)
    print("\n=== ANNUAL UPTIME (DAYS / YEAR) ===")
    for r in rows:
        print(
            f"{r['cycle'][:4]} | {r['orbit']:13s} | {r['mode']:36s} | "
            f"M>=5: {r['days_working_M5']:3d}/{r['total_days']} ({r['pct_working_M5']:5.1f}%) | "
            f"M>=8: {r['days_fullspeed_M8']:3d}/{r['total_days']} ({r['pct_fullspeed_M8']:5.1f}%) | "
            f"Win/Spr/Sum/Aut(M8)={r['winter_M8_days']}/{r['spring_M8_days']}/{r['summer_M8_days']}/{r['autumn_M8_days']}"
        )


if __name__ == "__main__":
    measure_speckle_by_season()
    compute_annual_uptime()
