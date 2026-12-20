# -*- coding: utf-8 -*-
"""Загрузка реального 2-годичного ряда Sentinel-1 RTC (одна орбита 65 DESC)
и опорной оптики Sentinel-2 L2A (NDVI, NDSI, SCL-снег) на полигон `forest`
(Тверская область, [35.75, 56.46, 35.85, 56.54], 2023-01-01 .. 2024-12-31).

Выходы:
  - data/forest_s1_rtc_2023_2024_orbit65.npz
  - data/forest_s1_rtc_2023_2024_stats.csv
  - data/forest_s2_phenology_2023_2024.csv
"""

from __future__ import annotations

import concurrent.futures
import csv
import datetime as dt
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil
import rasterio
import requests
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TASK_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(TASK_DIR, "data")
SAR_ROOT = os.path.dirname(TASK_DIR)
LOG_DIR = os.path.join(SAR_ROOT, "logs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

BBOX = [35.75, 56.46, 35.85, 56.54]  # forest (Tver region, EPSG:4326)
DATE_RANGE = "2023-01-01/2024-12-31"
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
SAS_URL_TMPL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/{col}"

LOG_PATH = os.path.join(LOG_DIR, f"seasonal_fetch_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log")


def log_msg(msg: str) -> None:
    now = dt.datetime.now().strftime("%Y:%m:%d:%H:%M:%S")
    ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    line = f"[{now}] [fetch_s1_s2] [RAM {ram_mb:.0f}MB] [VRAM 0MB] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def get_sas_token(collection: str) -> str:
    r = requests.get(SAS_URL_TMPL.format(col=collection), timeout=20)
    r.raise_for_status()
    return r.json()["token"]


def _read_s1_pair(args: Tuple[int, Any, str, Tuple[int, int]]) -> Dict[str, Any]:
    idx, item, tok, target_shape = args
    dstr = item.datetime.strftime("%Y-%m-%d")
    ts = item.datetime.strftime("%Y-%m-%dT%H:%M:%SZ")
    orbit = int(item.properties.get("sat:relative_orbit", -1))
    orbit_state = str(item.properties.get("sat:orbit_state", ""))

    out_h, out_w = target_shape
    vv_href = item.assets["vv"].href + "?" + tok
    vh_href = item.assets["vh"].href + "?" + tok

    for attempt in range(3):
        try:
            with rasterio.open(vv_href) as src_vv:
                b_proj = transform_bounds("EPSG:4326", src_vv.crs, *BBOX)
                win = from_bounds(*b_proj, transform=src_vv.transform)
                vv = src_vv.read(
                    1,
                    window=win,
                    out_shape=(out_h, out_w),
                    resampling=Resampling.bilinear,
                    boundless=True,
                    fill_value=np.nan,
                ).astype(np.float32)
                nodata_vv = src_vv.nodata
            with rasterio.open(vh_href) as src_vh:
                b_proj = transform_bounds("EPSG:4326", src_vh.crs, *BBOX)
                win = from_bounds(*b_proj, transform=src_vh.transform)
                vh = src_vh.read(
                    1,
                    window=win,
                    out_shape=(out_h, out_w),
                    resampling=Resampling.bilinear,
                    boundless=True,
                    fill_value=np.nan,
                ).astype(np.float32)
                nodata_vh = src_vh.nodata

            # Очищаем nodata и неположительные значения
            if nodata_vv is not None:
                vv[vv == nodata_vv] = np.nan
            if nodata_vh is not None:
                vh[vh == nodata_vh] = np.nan
            vv[(~np.isfinite(vv)) | (vv <= 1e-6)] = np.nan
            vh[(~np.isfinite(vh)) | (vh <= 1e-6)] = np.nan

            valid = np.isfinite(vv) & np.isfinite(vh)
            vfrac = float(np.mean(valid))
            vv_med_db = float(10.0 * np.log10(np.nanmedian(vv))) if vfrac > 0.05 else float("nan")
            vh_med_db = float(10.0 * np.log10(np.nanmedian(vh))) if vfrac > 0.05 else float("nan")
            ratio_db = vh_med_db - vv_med_db if np.isfinite(vv_med_db) and np.isfinite(vh_med_db) else float("nan")
            # Radar Vegetation Index для dual-pol Sentinel-1: RVI_dp = 4 * VH / (VV + VH)
            rvi_arr = 4.0 * vh[valid] / np.maximum(vv[valid] + vh[valid], 1e-8)
            rvi_med = float(np.median(rvi_arr)) if len(rvi_arr) else float("nan")

            return {
                "idx": idx,
                "date": dstr,
                "timestamp": ts,
                "orbit": orbit,
                "orbit_state": orbit_state,
                "vv": np.nan_to_num(vv, nan=0.0).astype(np.float32),
                "vh": np.nan_to_num(vh, nan=0.0).astype(np.float32),
                "valid_frac": vfrac,
                "vv_med_db": vv_med_db,
                "vh_med_db": vh_med_db,
                "vh_vv_db": ratio_db,
                "rvi_med": rvi_med,
            }
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"Failed S1 {dstr}: {e}") from e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_s1_timeseries() -> None:
    npz_path = os.path.join(DATA_DIR, "forest_s1_rtc_2023_2024_orbit65.npz")
    csv_path = os.path.join(DATA_DIR, "forest_s1_rtc_2023_2024_stats.csv")
    if os.path.exists(npz_path) and os.path.exists(csv_path):
        log_msg(f"S1 кэш уже существует: {npz_path} — пропуск загрузки")
        return

    log_msg(f"Поиск Sentinel-1 RTC для bbox={BBOX}, период={DATE_RANGE}")
    cat = Client.open(STAC_URL)
    items = sorted(
        cat.search(collections=["sentinel-1-rtc"], bbox=BBOX, datetime=DATE_RANGE).items(),
        key=lambda x: x.datetime,
    )
    # Выбираем самую частую относительную орбиту (строго одна геометрия пролёта)
    orbit_counts: Dict[Tuple[int, str], int] = {}
    for it in items:
        key = (int(it.properties.get("sat:relative_orbit", -1)), str(it.properties.get("sat:orbit_state", "")))
        orbit_counts[key] = orbit_counts.get(key, 0) + 1
    best_orbit = max(orbit_counts.items(), key=lambda kv: kv[1])[0]
    items = [
        it for it in items
        if (int(it.properties.get("sat:relative_orbit", -1)), str(it.properties.get("sat:orbit_state", ""))) == best_orbit
    ]
    # Дедупликация по календарной дате (если попали два перекрывающихся тайла одного пролёта)
    by_date: Dict[str, Any] = {}
    for it in items:
        d = it.datetime.strftime("%Y-%m-%d")
        if d not in by_date:
            by_date[d] = it
    items = [by_date[d] for d in sorted(by_date.keys())]
    log_msg(f"Отобрано {len(items)} уникальных дат орбиты {best_orbit}")

    tok = get_sas_token("sentinel-1-rtc")
    # Берём эталонную сетку из последнего снимка
    with rasterio.open(items[-1].assets["vv"].href + "?" + tok) as src0:
        b_proj = transform_bounds("EPSG:4326", src0.crs, *BBOX)
        win0 = from_bounds(*b_proj, transform=src0.transform)
        ref_arr = src0.read(1, window=win0)
        target_shape = (int(ref_arr.shape[0]), int(ref_arr.shape[1]))
        crs_str = str(src0.crs)
    log_msg(f"Эталонная сетка S1: shape={target_shape}, crs={crs_str}")

    tasks = [(i, it, tok, target_shape) for i, it in enumerate(items)]
    results: List[Dict[str, Any]] = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_read_s1_pair, tasks):
            results.append(res)
            if len(results) % 10 == 0 or len(results) == len(tasks):
                log_msg(
                    f"S1 прогресс: {len(results)}/{len(tasks)} "
                    f"(последняя {res['date']}: VV={res['vv_med_db']:+.2f} дБ, VH={res['vh_med_db']:+.2f} дБ, RVI={res['rvi_med']:.3f})"
                )

    results.sort(key=lambda r: r["date"])
    # Фильтруем кадры с неполным покрытием (< 85% валидных пикселей)
    kept = [r for r in results if r["valid_frac"] >= 0.85]
    dropped = [r["date"] for r in results if r["valid_frac"] < 0.85]
    if dropped:
        log_msg(f"Отброшены кадры с неполным покрытием (<85%): {dropped}")

    dates = np.array([r["date"] for r in kept])
    vv_stack = np.stack([r["vv"] for r in kept], axis=0).astype(np.float32)
    vh_stack = np.stack([r["vh"] for r in kept], axis=0).astype(np.float32)
    valid_fracs = np.array([r["valid_frac"] for r in kept], dtype=np.float32)

    np.savez_compressed(
        npz_path,
        dates=dates,
        vv=vv_stack,
        vh=vh_stack,
        valid_frac=valid_fracs,
        bbox=np.array(BBOX, dtype=np.float64),
        crs=np.array(crs_str),
        orbit=np.array(best_orbit[0], dtype=np.int32),
        orbit_state=np.array(best_orbit[1]),
    )
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["date", "doy", "year", "orbit", "orbit_state", "valid_frac", "vv_med_db", "vh_med_db", "vh_vv_db", "rvi_med"],
        )
        w.writeheader()
        for r in kept:
            d_obj = dt.date.fromisoformat(r["date"])
            w.writerow({
                "date": r["date"],
                "doy": d_obj.timetuple().tm_yday,
                "year": d_obj.year,
                "orbit": r["orbit"],
                "orbit_state": r["orbit_state"],
                "valid_frac": f"{r['valid_frac']:.4f}",
                "vv_med_db": f"{r['vv_med_db']:.3f}",
                "vh_med_db": f"{r['vh_med_db']:.3f}",
                "vh_vv_db": f"{r['vh_vv_db']:.3f}",
                "rvi_med": f"{r['rvi_med']:.4f}",
            })
    log_msg(f"S1 сохранён за {time.time()-t0:.1f}с: {npz_path} (shape={vv_stack.shape})")


def _read_s2_item(args: Tuple[Any, str]) -> Optional[Dict[str, Any]]:
    item, tok = args
    dstr = item.datetime.strftime("%Y-%m-%d")
    cloud_meta = float(item.properties.get("eo:cloud_cover", 100.0))
    # Читаем на сетке 180x130 (~50м) для быстрой и точной оценки медианных NDVI/NDSI/SCL по полигону
    oh, ow = 180, 130
    bands = {}
    for b in ("B03", "B04", "B08", "B11", "SCL"):
        href = item.assets[b].href + "?" + tok
        resamp = Resampling.nearest if b == "SCL" else Resampling.bilinear
        for attempt in range(2):
            try:
                with rasterio.open(href) as src:
                    b_proj = transform_bounds("EPSG:4326", src.crs, *BBOX)
                    win = from_bounds(*b_proj, transform=src.transform)
                    arr = src.read(1, window=win, out_shape=(oh, ow), resampling=resamp, boundless=True, fill_value=0)
                    bands[b] = arr.astype(np.float32)
                break
            except Exception:
                if attempt == 1:
                    return None
                time.sleep(1.0)

    scl = bands["SCL"].astype(np.int32)
    # Валидные безоблачные классы SCL: 4=vegetation, 5=bare_soils, 6=water, 7=unclassified, 11=snow_ice
    clear = np.isin(scl, [4, 5, 6, 7, 11])
    clear_frac = float(np.mean(clear))
    if clear_frac < 0.30:
        return None
    snow_scl_frac = float(np.mean(scl[clear] == 11))
    veg_scl_frac = float(np.mean(scl[clear] == 4))

    # Sentinel-2 L2A PB>=04.00 имеет offset -1000 в DN; вычитание 1000 только если значения > 1000 в среднем
    # Для безошибочной нормировки используем стандартное преобразование BOA = (DN - 1000)/10000 для дат >= 2022-01-25
    def to_refl(x: np.ndarray) -> np.ndarray:
        return np.clip((x - 1000.0) / 10000.0, 0.001, 1.0)

    b03 = to_refl(bands["B03"][clear])
    b04 = to_refl(bands["B04"][clear])
    b08 = to_refl(bands["B08"][clear])
    b11 = to_refl(bands["B11"][clear])

    ndvi = (b08 - b04) / np.maximum(b08 + b04, 1e-6)
    ndsi = (b03 - b11) / np.maximum(b03 + b11, 1e-6)
    snow_ndsi_frac = float(np.mean(ndsi > 0.40))
    d_obj = dt.date.fromisoformat(dstr)
    return {
        "date": dstr,
        "doy": d_obj.timetuple().tm_yday,
        "year": d_obj.year,
        "cloud_meta_pct": f"{cloud_meta:.1f}",
        "clear_frac": f"{clear_frac:.3f}",
        "ndvi_med": f"{float(np.median(ndvi)):.4f}",
        "ndsi_med": f"{float(np.median(ndsi)):.4f}",
        "snow_scl_frac": f"{snow_scl_frac:.3f}",
        "snow_ndsi_frac": f"{snow_ndsi_frac:.3f}",
        "veg_scl_frac": f"{veg_scl_frac:.3f}",
    }


def fetch_s2_phenology() -> None:
    csv_path = os.path.join(DATA_DIR, "forest_s2_phenology_2023_2024.csv")
    if os.path.exists(csv_path):
        log_msg(f"S2 кэш уже существует: {csv_path} — пропуск загрузки")
        return

    log_msg(f"Поиск Sentinel-2 L2A (cloud<45%) для bbox={BBOX}, период={DATE_RANGE}")
    cat = Client.open(STAC_URL)
    items = sorted(
        cat.search(
            collections=["sentinel-2-l2a"],
            bbox=BBOX,
            datetime=DATE_RANGE,
            query={"eo:cloud_cover": {"lt": 45}},
        ).items(),
        key=lambda x: x.datetime,
    )
    # Берём лучший (наименее облачный) тайл на каждую календарную дату
    by_date: Dict[str, Any] = {}
    for it in items:
        d = it.datetime.strftime("%Y-%m-%d")
        cc = float(it.properties.get("eo:cloud_cover", 100.0))
        if d not in by_date or cc < float(by_date[d].properties.get("eo:cloud_cover", 100.0)):
            by_date[d] = it
    uniq = [by_date[d] for d in sorted(by_date.keys())]
    log_msg(f"Отобрано {len(uniq)} уникальных дат Sentinel-2 L2A")

    tok = get_sas_token("sentinel-2-l2a")
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_read_s2_item, [(it, tok) for it in uniq]):
            if res is not None:
                rows.append(res)

    rows.sort(key=lambda r: r["date"])
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "date", "doy", "year", "cloud_meta_pct", "clear_frac",
                "ndvi_med", "ndsi_med", "snow_scl_frac", "snow_ndsi_frac", "veg_scl_frac",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    log_msg(f"S2 фенология сохранена за {time.time()-t0:.1f}с: {csv_path} ({len(rows)} безоблачных дат)")


def main() -> None:
    fetch_s1_timeseries()
    fetch_s2_phenology()


if __name__ == "__main__":
    main()
