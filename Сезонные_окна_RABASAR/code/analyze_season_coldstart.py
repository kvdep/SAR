# -*- coding: utf-8 -*-
"""Количественный анализ сезонных окон RABASAR на реальном 2-годичном ряде
Sentinel-1 RTC (59 дат, орбита 65 DESC, 2023–2024) + Sentinel-2 L2A (80 дат)
на полигоне `forest` (Тверская область).

Экспортирует в `../results/`:
  - season_timeline_2023_2024.csv       (все 59 дат, SAR + S2, точность SAR-only детектора)
  - season_coldstart_metrics.csv        (M=1..11 по 4 сезонам × 3 денойзера + стратегии холодного старта)
  - season_fullspeed_thresholds.csv     (теоретические и эмпирические пороги «полных оборотов» M*)
  - ../data/coldstart_crops_cache.npz   (кропы VH+гарь для визуализации fig2)
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil
import torch
from scipy.special import polygamma

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(TASK_DIR, "data")
RES_DIR = os.path.join(TASK_DIR, "results")
SAR_ROOT = os.path.dirname(TASK_DIR)
CODE_MAIN = os.path.join(SAR_ROOT, "HTML Визуализация", "код")
LOG_DIR = os.path.join(SAR_ROOT, "logs")
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

for p in (SAR_ROOT, CODE_MAIN):
    if p not in sys.path:
        sys.path.insert(0, p)

import filters_suite  # noqa: F401
import filters_proposed  # noqa: F401
import filters_literature_315 as flit
import rabasar_variants as rv
from filter_registry import compute_metrics

LOG_PATH = os.path.join(LOG_DIR, f"seasonal_coldstart_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
LOOKS_S1 = 4.4


def log_msg(msg: str) -> None:
    now = dt.datetime.now().strftime("%Y:%m:%d:%H:%M:%S")
    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    vram_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    line = f"[{now}] [analyze_coldstart] [RAM {ram_mb:.0f}MB] [VRAM {vram_mb:.0f}MB] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def classify_reference_season(dstr: str) -> str:
    """Физическая эталонная разметка сезонов 2023–2024 на полигоне forest
    по совокупности Sentinel-2 (NDVI/NDSI/SCL) и Sentinel-1 (VH/VV, RVI)."""
    d = dt.date.fromisoformat(dstr)
    if d.year == 2023:
        if d <= dt.date(2023, 3, 9) or d >= dt.date(2023, 11, 28):
            return "winter_snow"
        if d <= dt.date(2023, 5, 8):
            return "spring_bare"
        if d <= dt.date(2023, 9, 29):
            return "summer_veg"
        return "autumn_bare"
    else:
        # 2024: снег сошёл между 27 марта и 8 апреля; ранняя весна (S2 NDVI=0.72 уже 1 мая!);
        # бесснежная осень затянулась до середины декабря.
        if d <= dt.date(2024, 3, 27):
            return "winter_snow"
        if d <= dt.date(2024, 4, 20):
            return "spring_bare"
        if d <= dt.date(2024, 9, 23):
            return "summer_veg"
        return "autumn_bare"


def run_sar_only_causal_detector(vh_vv_arr: np.ndarray, vh_arr: np.ndarray) -> List[str]:
    """Чисто SAR-only каузальный детектор режима поверхности БЕЗ оптики и БЕЗ дат календаря.
    Использует кросс-поляризационное отношение VH/VV (дБ) с гистерезисом по 2 пролётам
    и детектор одиночных заморозковых/погодных выбросов по медиане VH.
    """
    n = len(vh_vv_arr)
    states: List[str] = []
    cur_state = "winter_snow" if vh_vv_arr[0] < -5.85 else ("bare_trees" if vh_vv_arr[0] > -5.18 else "summer_veg")
    for i in range(n):
        cr = float(vh_vv_arr[i])
        vh = float(vh_arr[i])
        # Проверка на одиночную аномалию (резкий провал VH > 1.8 дБ к медиане 3 предыдущих дат)
        if i >= 3:
            prev_med = float(np.median(vh_arr[max(0, i - 3):i]))
            if (vh - prev_med) < -1.80 and cur_state in ("summer_veg", "bare_trees") and cr > -5.90:
                states.append("weather_anomaly_drop")
                continue

        # Классификация текущего кадра по VH/VV
        if cr < -5.85:
            raw = "winter_snow"
        elif cr > -5.18:
            raw = "bare_trees"
        else:
            raw = "summer_veg"

        # 2-шаговое подтверждение (или резкий скачок > 0.9 дБ) для исключения дребезга границ
        if raw != cur_state:
            jump = abs(cr - float(vh_vv_arr[i - 1])) if i > 0 else 0.0
            prev_raw = None
            if i > 0:
                pcr = float(vh_vv_arr[i - 1])
                prev_raw = "winter_snow" if pcr < -5.85 else ("bare_trees" if pcr > -5.18 else "summer_veg")
            if jump >= 0.85 or prev_raw == raw:
                cur_state = raw
        states.append(cur_state)
    return states


def build_timeline_csv(
    dates: np.ndarray, vv_all: np.ndarray, vh_all: np.ndarray
) -> List[Dict[str, Any]]:
    s2_path = os.path.join(DATA_DIR, "forest_s2_phenology_2023_2024.csv")
    s2_rows = list(csv.DictReader(open(s2_path, encoding="utf-8-sig")))
    s2_dates = [dt.date.fromisoformat(r["date"]) for r in s2_rows]

    # Эталоны структуры 2023: медианное лето и медианная зима 2023
    idx_sum23 = [i for i, d in enumerate(dates) if classify_reference_season(str(d)) == "summer_veg" and str(d).startswith("2023")]
    idx_win23 = [i for i, d in enumerate(dates) if classify_reference_season(str(d)) == "winter_snow" and str(d).startswith("2023-0")]
    ref_sum23 = np.log(np.maximum(np.mean(vh_all[idx_sum23], axis=0), 1e-6))
    ref_win23 = np.log(np.maximum(np.mean(vh_all[idx_win23], axis=0), 1e-6))

    # Предварительно считаем ряды для SAR-only детектора
    vv_meds, vh_meds, cr_meds, rvi_meds = [], [], [], []
    for i in range(len(dates)):
        vvm = float(10.0 * np.log10(np.median(vv_all[i][vv_all[i] > 1e-6])))
        vhm = float(10.0 * np.log10(np.median(vh_all[i][vh_all[i] > 1e-6])))
        vv_meds.append(vvm)
        vh_meds.append(vhm)
        cr_meds.append(vhm - vvm)
        rvi_meds.append(float(np.median(4.0 * vh_all[i] / np.maximum(vv_all[i] + vh_all[i], 1e-8))))

    sar_auto = run_sar_only_causal_detector(np.array(cr_meds), np.array(vh_meds))

    rows: List[Dict[str, Any]] = []
    for i, dstr in enumerate(dates):
        dstr = str(dstr)
        d_obj = dt.date.fromisoformat(dstr)
        vh_log = np.log(np.maximum(vh_all[i], 1e-6))
        # Субсэмплинг шаг 4 для быстрой точной пространственной корреляции
        c_sum = float(np.corrcoef(vh_log[::4, ::4].ravel(), ref_sum23[::4, ::4].ravel())[0, 1])
        c_win = float(np.corrcoef(vh_log[::4, ::4].ravel(), ref_win23[::4, ::4].ravel())[0, 1])
        d_prev = (vh_meds[i] - vh_meds[i - 1]) if i > 0 else 0.0

        # Ближайший безоблачный кадр Sentinel-2
        gaps = [abs((d_obj - sd).days) for sd in s2_dates]
        best_j = int(np.argmin(gaps))
        gap_d = gaps[best_j]
        s2_ok = gap_d <= 15
        s2_r = s2_rows[best_j]

        ref_s = classify_reference_season(dstr)
        ref_3 = "bare_trees" if ref_s in ("spring_bare", "autumn_bare") else ref_s
        sar_match = (sar_auto[i] == ref_3)

        rows.append({
            "idx": i,
            "date": dstr,
            "year": d_obj.year,
            "doy": d_obj.timetuple().tm_yday,
            "vv_med_db": round(vv_meds[i], 3),
            "vh_med_db": round(vh_meds[i], 3),
            "vh_vv_db": round(cr_meds[i], 3),
            "rvi_med": round(rvi_meds[i], 4),
            "delta_vh_prev_db": round(d_prev, 3),
            "corr_vs_summer23": round(c_sum, 4),
            "corr_vs_winter23": round(c_win, 4),
            "s2_nearest_date": s2_r["date"],
            "s2_gap_days": gap_d,
            "s2_available_15d": s2_ok,
            "s2_ndvi_med": float(s2_r["ndvi_med"]) if s2_ok else "",
            "s2_ndsi_med": float(s2_r["ndsi_med"]) if s2_ok else "",
            "s2_snow_scl_frac": float(s2_r["snow_scl_frac"]) if s2_ok else "",
            "season_ref": ref_s,
            "sar_only_auto": sar_auto[i],
            "sar_only_match": sar_match,
        })

    write_csv(os.path.join(RES_DIR, "season_timeline_2023_2024.csv"), rows)
    acc = sum(1 for r in rows if r["sar_only_match"]) / len(rows)
    s2_miss = sum(1 for r in rows if not r["s2_available_15d"])
    log_msg(f"Таймлайн 2023–2024 готов: 59 дат, точность SAR-only детектора={acc*100:.1f}%, пропусков S2 (>15дн)={s2_miss}/59")
    return rows


def make_fire_mask(h: int, w: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Реалистичный полигон свежей гари в центре лесного массива (как в аудите §9–14)."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h // 2, w // 2
    # Неправильный контур гари ~100×80 px (~1 км × 0.8 км)
    ang = np.arctan2(yy - cy, xx - cx)
    rad = 42.0 + 9.0 * np.sin(3.0 * ang) + 6.0 * np.cos(2.0 * ang + 0.7)
    dist = np.sqrt(((yy - cy) / 1.15) ** 2 + ((xx - cx) / 0.92) ** 2)
    burn = dist <= rad
    # Внешнее контрольное кольцо живого леса вокруг гари (отступ 8..32 px)
    ring = (dist >= rad + 8.0) & (dist <= rad + 32.0)
    # Узкая пограничная полоса (внутренние 4 px vs внешние 4 px) для оценки резкости границы гари
    edge_in = (dist >= rad - 4.0) & (dist <= rad)
    edge_out = (dist > rad) & (dist <= rad + 4.0)
    return burn, ring, (edge_in, edge_out)


def evaluate_fire_and_metrics(
    raw_vv: np.ndarray,
    raw_vh: np.ndarray,
    ref2_vv: np.ndarray,
    ref2_vh: np.ndarray,
    run_fn,
    fire_mask_pack,
) -> Tuple[Dict[str, Any], np.ndarray]:
    t0 = time.perf_counter()
    out_vv, out_vh = run_fn(raw_vv, raw_vh)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    m = compute_metrics(
        raw_vv, out_vv, gt_lin=None, looks=LOOKS_S1,
        ref2_lin=ref2_vv, raw_vh=raw_vh, filt_vh=out_vh, ref2_vh=ref2_vh,
    )

    # Симуляция свежей гари ТОЛЬКО на целевом кадре t (не в суперизображении!):
    # падение VH = -2.89 дБ (фактор 0.514), VV = -1.80 дБ (фактор 0.661)
    burn, ring, (edge_in, edge_out) = fire_mask_pack
    f_vv = raw_vv.copy()
    f_vh = raw_vh.copy()
    f_vv[burn] *= 10.0 ** (-1.80 / 10.0)
    f_vh[burn] *= 10.0 ** (-2.89 / 10.0)
    _, out_vh_fire = run_fn(f_vv, f_vh)

    db_fire = 10.0 * np.log10(np.maximum(out_vh_fire, 1e-8))
    mu_b = float(np.mean(db_fire[burn]))
    mu_r = float(np.mean(db_fire[ring]))
    sd_b = float(np.std(db_fire[burn]))
    sd_r = float(np.std(db_fire[ring]))
    fire_cnr = abs(mu_r - mu_b) / max(np.sqrt(0.5 * (sd_b ** 2 + sd_r ** 2)), 1e-6)
    fire_edge = float(np.mean(db_fire[edge_in]) - np.mean(db_fire[edge_out]))
    fire_drop = float(mu_b - mu_r)

    res = {
        "judge1_status": m["judge1_status"],
        "judge1_score": round(float(m["judge1_score"]), 4),
        "vh_judge1_score": round(float(m.get("vh_judge1_score") or 0.0), 4),
        "j2_same_season_rmse_pct": round(float(m.get("judge2_rmse_pct") or 0.0), 2),
        "j2_same_season_rmse_vh_pct": round(float(m.get("vh_judge2_rmse_pct") or 0.0), 2),
        "bias_vv_db": round(float(m["judge1_bias_db"]), 4),
        "bias_vh_db": round(float(m.get("vh_bias_db") or 0.0), 4),
        "enl": round(float(m["enl"]), 2),
        "epi": round(float(m["epi"]), 4),
        "d_rho": round(float(m["judge1_d_rho"]), 4),
        "fire_cnr_vh": round(fire_cnr, 3),
        "fire_edge_vh_db": round(fire_edge, 3),
        "fire_drop_vh_db": round(fire_drop, 3),
        "time_ms": round(elapsed_ms, 1),
    }
    return res, out_vh_fire


def _denom_var_share_pct(m_sup: int, looks: float = LOOKS_S1) -> float:
    """Точная доля дисперсии знаменателя в суммарной дисперсии LOO-отношения: psi1(M_s*L) / (psi1(L) + psi1(M_s*L))."""
    if m_sup <= 0:
        return 100.0
    v_num = float(polygamma(1, looks))
    v_den = float(polygamma(1, m_sup * looks))
    return float(v_den / (v_num + v_den) * 100.0)


def run_coldstart_experiment(
    dates: np.ndarray, vv_all: np.ndarray, vh_all: np.ndarray
) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_msg(f"Запуск эксперимента холодного старта на устройстве: {dev}")

    h0, w0 = vv_all.shape[1], vv_all.shape[2]
    y0, x0 = (h0 - 512) // 2, (w0 - 512) // 2
    vv_c = vv_all[:, y0:y0 + 512, x0:x0 + 512].astype(np.float32)
    vh_c = vh_all[:, y0:y0 + 512, x0:x0 + 512].astype(np.float32)
    fire_pack = make_fire_mask(512, 512)

    def idxs_of(year: int, season: str, exclude_dates: Tuple[str, ...] = ()) -> List[int]:
        return [
            i for i, d in enumerate(dates)
            if str(d).startswith(str(year))
            and classify_reference_season(str(d)) == season
            and str(d) not in exclude_dates
        ]

    ref_map = {
        "summer_veg": (
            np.mean(vv_c[idxs_of(2023, "summer_veg")], axis=0),
            np.mean(vh_c[idxs_of(2023, "summer_veg")], axis=0),
        ),
        "winter_snow": (
            np.mean(vv_c[idxs_of(2023, "winter_snow", ("2023-01-20", "2023-11-28", "2023-12-10", "2023-12-22"))], axis=0),
            np.mean(vh_c[idxs_of(2023, "winter_snow", ("2023-01-20", "2023-11-28", "2023-12-10", "2023-12-22"))], axis=0),
        ),
        "autumn_bare": (
            np.mean(vv_c[idxs_of(2023, "autumn_bare", ("2023-10-11",))], axis=0),
            np.mean(vh_c[idxs_of(2023, "autumn_bare", ("2023-10-11",))], axis=0),
        ),
        "spring_bare": (
            np.mean(vv_c[idxs_of(2023, "spring_bare", ("2023-03-21",))], axis=0),
            np.mean(vh_c[idxs_of(2023, "spring_bare", ("2023-03-21",))], axis=0),
        ),
    }

    summer24 = idxs_of(2024, "summer_veg", ("2024-09-23",))
    winter24 = idxs_of(2024, "winter_snow")
    autumn24 = idxs_of(2024, "autumn_bare")
    spring24 = idxs_of(2024, "spring_bare")
    spring23 = idxs_of(2023, "spring_bare", ("2023-03-21",))

    # Строго каузальные пулы: в same_pool попадают ТОЛЬКО кадры строго ДО target_idx (i < target_idx)
    scenarios = [
        {
            "season": "summer_veg",
            "year": 2024,
            "target_idx": summer24[-1],
            "same_pool": [i for i in summer24 if i < summer24[-1]],
            "prev_pool": winter24[-4:] + spring24,
            "prev_year_same": idxs_of(2023, "summer_veg"),
            "m_grid": [1, 2, 3, 4, 5, 6, 8, 10, 11],
        },
        {
            "season": "winter_snow",
            "year": 2024,
            "target_idx": winter24[-1],
            "same_pool": [i for i in winter24 if i < winter24[-1]],
            "prev_pool": idxs_of(2023, "autumn_bare")[-3:] + idxs_of(2023, "summer_veg")[-3:],
            "prev_year_same": idxs_of(2023, "winter_snow", ("2023-01-20", "2023-11-28", "2023-12-10", "2023-12-22")),
            "m_grid": [1, 2, 3, 4, 5, 6, 8],
        },
        {
            "season": "autumn_bare",
            "year": 2024,
            "target_idx": autumn24[-2],
            "same_pool": [i for i in autumn24 if i < autumn24[-2]],
            "prev_pool": summer24[-6:],
            "prev_year_same": idxs_of(2023, "autumn_bare", ("2023-10-11",)),
            "m_grid": [1, 2, 3, 4, 5, 6],
        },
        {
            "season": "spring_bare",
            "year": 2024,
            "target_idx": spring24[-1],
            "same_pool": [i for i in spring24 if i < spring24[-1]],
            "prev_pool": winter24[-5:],
            "prev_year_same": spring23,
            "m_grid": [1, 2],
        },
    ]

    gr2r_weights = os.path.join(SAR_ROOT, "HTML Визуализация", "веса", "rabasar_ablation", "gr2r_synth_l44.pth")
    denoisers = [
        ("sd_nagao", "loo", {"sd_alpha": 0.20, "sd_win": 5}),
        ("log_kuwahara", "loo", {"denoiser_kwargs": {"radius": 2}}),
        ("gr2r_ext", "loo", {"weights_path": gr2r_weights, "denoiser_kwargs": {"alpha_split": 0.25, "mc_samples": 2, "use_ratio_looks": True}}),
    ]

    all_rows: List[Dict[str, Any]] = []
    crops_to_save: Dict[str, np.ndarray] = {}

    for sc in scenarios:
        season = sc["season"]
        t_idx = sc["target_idx"]
        t_date = str(dates[t_idx])
        assert all(i < t_idx for i in sc["same_pool"]), f"Нарушена каузальность в {season}: pool={sc['same_pool']} vs target={t_idx}"
        raw_vv = vv_c[t_idx]
        raw_vh = vh_c[t_idx]
        ref2_vv, ref2_vh = ref_map[season]
        log_msg(f"=== Сезон {season} (цель {t_date}, строго каузальных кадров={len(sc['same_pool'])}) ===")

        if season == "summer_veg":
            burn, ring, _ = fire_pack
            f_vh = raw_vh.copy()
            f_vh[burn] *= 10.0 ** (-2.89 / 10.0)
            crops_to_save["raw_summer_vh_fire"] = f_vh
            crops_to_save["burn_mask"] = burn.astype(np.uint8)

        single_methods = [
            ("single_raw", lambda a, b: (a.copy(), b.copy())),
            ("single_tau_p", lambda a, b: filters_proposed.filter_tau_p(a, b, radius=2, h_param=1.8)),
            ("single_sd_nagao", lambda a, b: flit.filter_sd_nagao(a, b, looks=LOOKS_S1, alpha_sig=0.20, win=5)),
            ("single_gr2r", lambda a, b: flit.filter_gr2r_gamma(a, b, alpha_split=0.25, mc_samples=2)),
        ]
        for sname, sfn in single_methods:
            res, vh_fire = evaluate_fire_and_metrics(raw_vv, raw_vh, ref2_vv, ref2_vh, sfn, fire_pack)
            all_rows.append({
                "season": season,
                "target_date": t_date,
                "strategy": sname,
                "denoiser": sname,
                "super_mode": "none",
                "m_window": 1,
                "m_super_eff": 0,
                "denom_noise_share_pct": 100.0,
                "days_12d_orbit": 0,
                "days_6d_orbit": 0,
                **res,
            })
            if season == "summer_veg" and sname in ("single_tau_p", "single_sd_nagao"):
                crops_to_save[f"summer_{sname}"] = vh_fire

        pool = sc["same_pool"]
        for d_name, s_mode, d_extra in denoisers:
            for M in sc["m_grid"]:
                if M == 1 or (M - 1 > len(pool)):
                    continue
                chosen = pool[-(M - 1):]
                st_vv_base = [vv_c[k] for k in chosen]
                st_vh_base = [vh_c[k] for k in chosen]

                def make_run(stv, sth, dn=d_name, sm=s_mode, ex=d_extra, blend=0.0):
                    def _fn(a, b):
                        return rv.apply_rabasar_variant(
                            a, b,
                            temporal_stack_vv=stv + [a],
                            temporal_stack_vh=sth + [b],
                            temporal_target_index=len(stv),
                            temporal_positions=list(range(len(stv) + 1)),
                            super_mode=sm,
                            blend_super=blend,
                            ratio_denoiser=dn,
                            target_device=dev,
                            **ex,
                        )
                    return _fn

                res, vh_fire = evaluate_fire_and_metrics(
                    raw_vv, raw_vh, ref2_vv, ref2_vh, make_run(st_vv_base, st_vh_base), fire_pack
                )
                m_sup = M - 1
                noise_share = _denom_var_share_pct(m_sup)
                all_rows.append({
                    "season": season,
                    "target_date": t_date,
                    "strategy": "causal_same_season",
                    "denoiser": d_name,
                    "super_mode": s_mode,
                    "m_window": M,
                    "m_super_eff": m_sup,
                    "denom_noise_share_pct": round(noise_share, 2),
                    "days_12d_orbit": (M - 1) * 12,
                    "days_6d_orbit": (M - 1) * 6,
                    **res,
                })
                if season == "summer_veg" and d_name == "sd_nagao" and M in (2, 3, 5, 8, 11):
                    crops_to_save[f"summer_sdnagao_M{M}"] = vh_fire
                if season == "summer_veg" and d_name == "log_kuwahara" and M in (2, 5, 11):
                    crops_to_save[f"summer_kuwahara_M{M}"] = vh_fire

                if d_name == "sd_nagao" and M in (2, 3):
                    res_b, _ = evaluate_fire_and_metrics(
                        raw_vv, raw_vh, ref2_vv, ref2_vh, make_run(st_vv_base, st_vh_base, blend=0.20), fire_pack
                    )
                    all_rows.append({
                        "season": season,
                        "target_date": t_date,
                        "strategy": "short_blend_super_020",
                        "denoiser": d_name,
                        "super_mode": s_mode,
                        "m_window": M,
                        "m_super_eff": m_sup,
                        "denom_noise_share_pct": round(noise_share, 2),
                        "days_12d_orbit": (M - 1) * 12,
                        "days_6d_orbit": (M - 1) * 6,
                        **res_b,
                    })
                    # Проверка гипотезы научрука: усреднение по «легко обесшумленным» снимкам (loo_light) на M=2, 3
                    res_l, _ = evaluate_fire_and_metrics(
                        raw_vv, raw_vh, ref2_vv, ref2_vh, make_run(st_vv_base, st_vh_base, sm="loo_light", blend=0.0), fire_pack
                    )
                    all_rows.append({
                        "season": season,
                        "target_date": t_date,
                        "strategy": "short_loo_light_denoised",
                        "denoiser": d_name,
                        "super_mode": "loo_light",
                        "m_window": M,
                        "m_super_eff": m_sup,
                        "denom_noise_share_pct": round(_denom_var_share_pct(max(1, int(round(m_sup * 2.2)))), 2),
                        "days_12d_orbit": (M - 1) * 12,
                        "days_6d_orbit": (M - 1) * 6,
                        **res_l,
                    })

        prev_ids = sc["prev_pool"][-5:]
        st_prev_vv = [vv_c[k] for k in prev_ids]
        st_prev_vh = [vh_c[k] for k in prev_ids]
        for smode, strat in (("loo", "mix_prev_season_M6_loo"), ("bwam_joint", "mix_prev_season_M6_bwam")):
            for d_name, _, d_extra in denoisers[:2]:
                def _fn_mix(a, b, stv=st_prev_vv, sth=st_prev_vh, dn=d_name, sm=smode, ex=d_extra):
                    return rv.apply_rabasar_variant(
                        a, b,
                        temporal_stack_vv=stv + [a],
                        temporal_stack_vh=sth + [b],
                        temporal_target_index=len(stv),
                        temporal_positions=list(range(len(stv) + 1)),
                        super_mode=sm,
                        blend_super=0.0,
                        ratio_denoiser=dn,
                        target_device=dev,
                        **ex,
                    )
                res_m, vh_fire_m = evaluate_fire_and_metrics(raw_vv, raw_vh, ref2_vv, ref2_vh, _fn_mix, fire_pack)
                all_rows.append({
                    "season": season,
                    "target_date": t_date,
                    "strategy": strat,
                    "denoiser": d_name,
                    "super_mode": smode,
                    "m_window": len(prev_ids) + 1,
                    "m_super_eff": len(prev_ids),
                    "denom_noise_share_pct": round(_denom_var_share_pct(len(prev_ids)), 2),
                    "days_12d_orbit": 0,
                    "days_6d_orbit": 0,
                    **res_m,
                })
                if season == "summer_veg" and d_name == "sd_nagao" and strat == "mix_prev_season_M6_loo":
                    crops_to_save["summer_mix_prev_winter"] = vh_fire_m

        py_ids = sc["prev_year_same"]
        st_py_vv = [vv_c[k] for k in py_ids]
        st_py_vh = [vh_c[k] for k in py_ids]
        cy_ref_vv = np.mean(vv_c[sc["same_pool"]], axis=0) if len(sc["same_pool"]) > 0 else ref2_vv
        cy_ref_vh = np.mean(vh_c[sc["same_pool"]], axis=0) if len(sc["same_pool"]) > 0 else ref2_vh
        for smode, strat in (
            ("loo", "cross_year_2023_loo"),
            ("bwam_joint", "cross_year_2023_bwam"),
            ("bwam_light", "cross_year_2023_bwam_light"),
        ):
            for d_name, _, d_extra in denoisers[:2]:
                def _fn_cy(a, b, stv=st_py_vv, sth=st_py_vh, dn=d_name, sm=smode, ex=d_extra):
                    return rv.apply_rabasar_variant(
                        a, b,
                        temporal_stack_vv=stv + [a],
                        temporal_stack_vh=sth + [b],
                        temporal_target_index=len(stv),
                        temporal_positions=list(range(len(stv) + 1)),
                        super_mode=sm,
                        blend_super=0.0,
                        ratio_denoiser=dn,
                        target_device=dev,
                        **ex,
                    )
                res_cy, vh_fire_cy = evaluate_fire_and_metrics(raw_vv, raw_vh, cy_ref_vv, cy_ref_vh, _fn_cy, fire_pack)
                all_rows.append({
                    "season": season,
                    "target_date": t_date,
                    "strategy": strat,
                    "denoiser": d_name,
                    "super_mode": smode,
                    "m_window": len(py_ids) + 1,
                    "m_super_eff": len(py_ids),
                    "denom_noise_share_pct": round(_denom_var_share_pct(len(py_ids)), 2),
                    "days_12d_orbit": 0,
                    "days_6d_orbit": 0,
                    **res_cy,
                })
                if season == "summer_veg" and d_name == "sd_nagao" and strat == "cross_year_2023_bwam":
                    crops_to_save["summer_cross_year_2023_bwam"] = vh_fire_cy

    write_csv(os.path.join(RES_DIR, "season_coldstart_metrics.csv"), all_rows)
    np.savez_compressed(os.path.join(DATA_DIR, "coldstart_crops_cache.npz"), **crops_to_save)
    log_msg(f"Метрики холодного старта сохранены: {len(all_rows)} строк")

    th_rows: List[Dict[str, Any]] = []
    emp_sd = {int(r["m_window"]): r for r in all_rows if r["season"] == "summer_veg" and r["strategy"] == "causal_same_season" and r["denoiser"] == "sd_nagao"}
    emp_ku = {int(r["m_window"]): r for r in all_rows if r["season"] == "summer_veg" and r["strategy"] == "causal_same_season" and r["denoiser"] == "log_kuwahara"}
    max_m_sd = max(emp_sd.keys())
    enl_max_sd = float(emp_sd[max_m_sd]["enl"])
    cnr_max_sd = float(emp_sd[max_m_sd]["fire_cnr_vh"])

    for M in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 20]:
        m_loo = max(M - 1, 0)
        l_sup_am = M * LOOKS_S1
        l_sup_loo = m_loo * LOOKS_S1
        if m_loo > 0:
            denom_share_loo = _denom_var_share_pct(m_loo)
            l_ratio_loo = LOOKS_S1 * m_loo / (m_loo + 1.0)
            ratio_efficiency = l_ratio_loo / LOOKS_S1 * 100.0
        else:
            denom_share_loo = 100.0
            l_ratio_loo = 0.0
            ratio_efficiency = 0.0

        sd_r = emp_sd.get(M)
        ku_r = emp_ku.get(M)
        if M == 1:
            stage = "Холодный старт (только single-date)"
        elif M <= 3:
            stage = "Разгон (высокий шум знаменателя >30%)"
        elif M <= 5:
            stage = "Рабочий режим (80% эффективности)"
        elif M <= 8:
            stage = "Почти полные обороты (85–90%)"
        else:
            stage = "Полные обороты (насыщение >=90%)"

        th_rows.append({
            "M_frames": M,
            "days_12d_S1A": (M - 1) * 12,
            "days_6d_S1AC": (M - 1) * 6,
            "L_super_AM": round(l_sup_am, 1),
            "L_super_LOO": round(l_sup_loo, 1),
            "L_ratio_eff_LOO": round(l_ratio_loo, 2),
            "ratio_efficiency_pct": round(ratio_efficiency, 1),
            "denom_noise_share_LOO_pct": round(denom_share_loo, 1),
            "emp_summer_sdnagao_ENL": sd_r["enl"] if sd_r else "",
            "emp_summer_sdnagao_ENL_pct_of_M11": round(float(sd_r["enl"]) / enl_max_sd * 100.0, 1) if sd_r else "",
            "emp_summer_sdnagao_FireCNR": sd_r["fire_cnr_vh"] if sd_r else "",
            "emp_summer_sdnagao_FireCNR_pct": round(float(sd_r["fire_cnr_vh"]) / cnr_max_sd * 100.0, 1) if sd_r else "",
            "emp_summer_sdnagao_J2_pct": sd_r["j2_same_season_rmse_pct"] if sd_r else "",
            "emp_summer_kuwahara_J1": ku_r["judge1_score"] if ku_r else "",
            "regime_stage": stage,
        })
    write_csv(os.path.join(RES_DIR, "season_fullspeed_thresholds.csv"), th_rows)
    log_msg("Таблица порогов полных оборотов сохранена.")


def main() -> None:
    npz_path = os.path.join(DATA_DIR, "forest_s1_rtc_2023_2024_orbit65.npz")
    z = np.load(npz_path, allow_pickle=True)
    dates = z["dates"]
    vv_all = z["vv"]
    vh_all = z["vh"]
    log_msg(f"Загружен стек S1: shape={vv_all.shape}, даты={dates[0]} .. {dates[-1]}")

    build_timeline_csv(dates, vv_all, vh_all)
    run_coldstart_experiment(dates, vv_all, vh_all)


if __name__ == "__main__":
    main()
