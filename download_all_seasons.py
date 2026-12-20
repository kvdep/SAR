# -*- coding: utf-8 -*-
"""Загрузка единоорбитных сезонных срезов Sentinel-1 RTC (зима, весна, лето, осень).

Ключевые инварианты:
1. Для каждой сцены выбирается ОДНА относительная орбита (sat:relative_orbit, sat:orbit_state),
   обеспечивающая максимальное минимальное покрытие bbox по всем 4 сезонам.
   Смешение ascending/descending или разных относительных орбит строго запрещено.
2. Nodata / NaN / <=0 сохраняются строго как 0.0 (ниже SAR_NODATA_EPS = 1e-5),
   чтобы маска валидных пикселей работала корректно без фальшивых констант 0.01/0.002.
3. При расхождении формы окна на +-1..2 пикселя выполняется обрезка по общему
   минимальному размеру (без билинейного размытия nodata).
4. Файл raw_<scene>.npz синхронно создаётся из spring-среза seasons_<scene>.npz,
   и все локальные зеркала кэша обновляются идентичными файлами.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "data_cache")
MIRROR_CACHE_DIRS = [
    os.path.join(BASE_DIR, "HTML Визуализация", "temp", "data_cache"),
    os.path.join(BASE_DIR, "temp", "data_cache"),
]
os.makedirs(CACHE_DIR, exist_ok=True)

SAR_NODATA_EPS = 1e-5

SCENES: Dict[str, List[float]] = {
    "benevento": [14.70, 41.10, 14.80, 41.20],
    "rome": [12.45, 41.85, 12.55, 41.95],
    "serre_poncon": [6.30, 44.50, 6.40, 44.60],
    "forest": [35.75, 56.46, 35.85, 56.54],
    "city": [37.55, 55.70, 37.65, 55.80],
    "water": [33.40, 44.55, 33.55, 44.65],
    "desert": [47.75, 46.75, 47.85, 46.85],
    "mountain": [42.40, 43.30, 42.50, 43.40],
}

SEASONS: Dict[str, Tuple[str, str, str]] = {
    "winter": ("2023-01-05T00:00:00Z", "2023-01-31T23:59:59Z", "Январь (Зима)"),
    "spring": ("2023-04-05T00:00:00Z", "2023-04-30T23:59:59Z", "Апрель (Весна)"),
    "summer": ("2023-07-05T00:00:00Z", "2023-07-31T23:59:59Z", "Июль (Лето)"),
    "autumn": ("2023-10-05T00:00:00Z", "2023-10-31T23:59:59Z", "Октябрь (Осень)"),
}

SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"


def get_sas_token() -> str:
    req = urllib.request.urlopen(TOKEN_URL, timeout=15)
    data = json.loads(req.read().decode("utf-8"))
    return str(data["token"])


def _bbox_coverage_fraction(item: Dict[str, Any], bbox: List[float]) -> float:
    """Доля площади bbox, покрытая геометрией STAC-элемента."""
    geom = item.get("geometry")
    if not geom:
        return 0.0
    try:
        from shapely.geometry import box, shape
        poly_bbox = box(*bbox)
        if poly_bbox.area <= 0:
            return 0.0
        poly_item = shape(geom)
        return float(poly_bbox.intersection(poly_item).area / poly_bbox.area)
    except Exception:
        # Фоллбэк по item.bbox при отсутствии shapely
        ib = item.get("bbox")
        if not ib or len(ib) < 4:
            return 0.0
        ix0 = max(bbox[0], ib[0])
        iy0 = max(bbox[1], ib[1])
        ix1 = min(bbox[2], ib[2])
        iy1 = min(bbox[3], ib[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        return float(((ix1 - ix0) * (iy1 - iy0)) / ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))


def _search_stac_season(bbox: List[float], t_start: str, t_end: str) -> List[Dict[str, Any]]:
    query = {
        "collections": ["sentinel-1-rtc"],
        "bbox": bbox,
        "datetime": f"{t_start}/{t_end}",
        "limit": 50,
    }
    req = urllib.request.Request(
        SEARCH_URL,
        data=json.dumps(query).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
    return list(resp.get("features", []))


def select_best_single_orbit(
    bbox: List[float],
    seasons: Dict[str, Tuple[str, str, str]],
) -> Tuple[Tuple[int, str], Dict[str, Dict[str, Any]]]:
    """Подбирает ОДНУ относительную орбиту (relative_orbit, orbit_state) с лучшим покрытием во всех 4 сезонах."""
    per_season_orbits: Dict[str, Dict[Tuple[int, str], Tuple[float, str, Dict[str, Any]]]] = {}
    for s_key, (t_start, t_end, _) in seasons.items():
        feats = _search_stac_season(bbox, t_start, t_end)
        best_for_orbit: Dict[Tuple[int, str], Tuple[float, str, Dict[str, Any]]] = {}
        for feat in feats:
            props = feat.get("properties", {})
            rel = props.get("sat:relative_orbit")
            state = str(props.get("sat:orbit_state", "")).lower()
            if rel is None or state not in ("ascending", "descending"):
                continue
            key = (int(rel), state)
            cov = _bbox_coverage_fraction(feat, bbox)
            dt = str(props.get("datetime", ""))[:10]
            prev = best_for_orbit.get(key)
            # При равном покрытии предпочитаем дату ближе к середине месяца (15 число)
            day_dist = abs(int(dt[8:10]) - 15) if len(dt) >= 10 and dt[8:10].isdigit() else 15
            if prev is None:
                best_for_orbit[key] = (cov, dt, feat)
            else:
                prev_cov, prev_dt, _ = prev
                prev_dist = abs(int(prev_dt[8:10]) - 15) if len(prev_dt) >= 10 and prev_dt[8:10].isdigit() else 15
                if (cov > prev_cov + 1e-4) or (abs(cov - prev_cov) <= 1e-4 and day_dist < prev_dist):
                    best_for_orbit[key] = (cov, dt, feat)
        per_season_orbits[s_key] = best_for_orbit

    common_orbits = sorted(
        set.intersection(*(set(m.keys()) for m in per_season_orbits.values()))
        if per_season_orbits
        else set()
    )
    if not common_orbits:
        raise RuntimeError(f"Нет общей относительной орбиты Sentinel-1 RTC по всем 4 сезонам для bbox={bbox}")

    best_orbit = None
    best_score = (-1.0, -1.0)
    for orb in common_orbits:
        covs = [per_season_orbits[s][orb][0] for s in seasons]
        score = (min(covs), float(np.mean(covs)))
        if score > best_score:
            best_score = score
            best_orbit = orb

    assert best_orbit is not None
    selected = {s: per_season_orbits[s][best_orbit][2] for s in seasons}
    return best_orbit, selected


def _clean_rtc_band(arr: np.ndarray, nodata_val: Optional[float]) -> np.ndarray:
    """Оставляет валидные положительные значения интенсивности; nodata/NaN/<=0 -> строго 0.0."""
    out = arr.astype(np.float32, copy=True)
    bad = ~np.isfinite(out) | (out <= SAR_NODATA_EPS)
    if nodata_val is not None and np.isfinite(nodata_val):
        bad |= np.isclose(out, float(nodata_val), rtol=0.0, atol=1e-7)
    out[bad] = 0.0
    return out


def _sync_to_mirrors(src_path: str) -> None:
    fname = os.path.basename(src_path)
    for mdir in MIRROR_CACHE_DIRS:
        if os.path.isdir(mdir):
            dst = os.path.join(mdir, fname)
            if os.path.abspath(dst) != os.path.abspath(src_path):
                shutil.copy2(src_path, dst)


def download_scene(sc_key: str, bbox: List[float], token: str, force: bool = False) -> None:
    out_seasons = os.path.join(CACHE_DIR, f"seasons_{sc_key}.npz")
    out_raw = os.path.join(CACHE_DIR, f"raw_{sc_key}.npz")

    if not force and os.path.exists(out_seasons):
        with np.load(out_seasons) as z:
            if bool(z["orbit_consistent"]) if "orbit_consistent" in z else False:
                print(f"[ПРОПУСК] {sc_key}: уже единоорбитный ({z['relative_orbit']} {z['orbit_state']}).")
                if not os.path.exists(out_raw):
                    np.savez_compressed(
                        out_raw,
                        vv=z["spring_vv"],
                        vh=z["spring_vh"],
                        bbox=z["bbox"],
                        date=z["spring_date"],
                        relative_orbit=z["relative_orbit"],
                        orbit_state=z["orbit_state"],
                    )
                _sync_to_mirrors(out_seasons)
                _sync_to_mirrors(out_raw)
                return

    print(f"\n[СЦЕНА: {sc_key.upper()}] bbox={bbox}")
    (rel_orbit, orbit_state), selected_items = select_best_single_orbit(bbox, SEASONS)
    print(f"  -> Выбрана единая орбита: relative_orbit={rel_orbit}, orbit_state={orbit_state}")

    raw_vv_map: Dict[str, np.ndarray] = {}
    raw_vh_map: Dict[str, np.ndarray] = {}
    dates_map: Dict[str, str] = {}
    crs_str = ""

    for s_key, (_, _, s_label) in SEASONS.items():
        item = selected_items[s_key]
        dt = str(item["properties"].get("datetime", ""))[:10]
        vv_href = item["assets"]["vv"]["href"]
        vh_href = item["assets"]["vh"]["href"]

        with rasterio.open(f"{vv_href}?{token}") as src_vv, rasterio.open(f"{vh_href}?{token}") as src_vh:
            crs_str = str(src_vv.crs)
            tb = transform_bounds("EPSG:4326", src_vv.crs, *bbox)
            win = from_bounds(*tb, src_vv.transform).round_offsets().round_lengths()
            vv = _clean_rtc_band(src_vv.read(1, window=win), src_vv.nodata)
            vh = _clean_rtc_band(src_vh.read(1, window=win), src_vh.nodata)

        raw_vv_map[s_key] = vv
        raw_vh_map[s_key] = vh
        dates_map[s_key] = dt
        valid_frac = float(np.mean((vv > SAR_NODATA_EPS) & (vh > SAR_NODATA_EPS)))
        v_vv = vv[vv > SAR_NODATA_EPS]
        v_vh = vh[vh > SAR_NODATA_EPS]
        print(
            f"  -> {s_key:6s} ({s_label}): date={dt}, shape={vv.shape}, "
            f"valid={valid_frac:.3f}, mean_VV={float(v_vv.mean()) if v_vv.size else 0.0:.4f}, "
            f"mean_VH={float(v_vh.mean()) if v_vh.size else 0.0:.4f}"
        )

    # Обрезка до общего минимального размера (без билинейного сглаживания/смазывания nodata)
    min_h = min(arr.shape[0] for arr in raw_vv_map.values())
    min_w = min(arr.shape[1] for arr in raw_vv_map.values())

    scene_data: Dict[str, Any] = {
        "bbox": np.array(bbox, dtype=np.float64),
        "relative_orbit": np.int32(rel_orbit),
        "orbit_state": np.array(orbit_state),
        "orbit_consistent": np.bool_(True),
        "crs": np.array(crs_str),
    }
    for s_key in SEASONS:
        scene_data[f"{s_key}_vv"] = raw_vv_map[s_key][:min_h, :min_w].astype(np.float32)
        scene_data[f"{s_key}_vh"] = raw_vh_map[s_key][:min_h, :min_w].astype(np.float32)
        scene_data[f"{s_key}_date"] = np.array(dates_map[s_key])

    np.savez_compressed(out_seasons, **scene_data)
    np.savez_compressed(
        out_raw,
        vv=scene_data["spring_vv"],
        vh=scene_data["spring_vh"],
        bbox=scene_data["bbox"],
        date=scene_data["spring_date"],
        relative_orbit=scene_data["relative_orbit"],
        orbit_state=scene_data["orbit_state"],
        orbit_consistent=np.bool_(True),
        crs=scene_data["crs"],
    )
    _sync_to_mirrors(out_seasons)
    _sync_to_mirrors(out_raw)
    print(f"[СОХРАНЕНО] {out_seasons} + {out_raw} (shape={(min_h, min_w)}, orbit=({rel_orbit}, {orbit_state}))")


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка единоорбитных сезонных срезов Sentinel-1 RTC")
    parser.add_argument("--force", action="store_true", help="Перезагрузить все сцены принудительно")
    parser.add_argument("--scenes", nargs="*", default=None, help="Список конкретных сцен (по умолчанию все 8)")
    args = parser.parse_args()

    force = bool(args.force or os.environ.get("SAR_FORCE_REDOWNLOAD") == "1")
    target_scenes = args.scenes if args.scenes else list(SCENES.keys())

    print("=" * 72)
    print("ЗАГРУЗКА ЕДИНООРБИТНЫХ СЕЗОННЫХ СРЕЗОВ SENTINEL-1 RTC (4 СЕЗОНА)")
    print("=" * 72)
    token = get_sas_token()
    print("[OK] SAS-токен Planetary Computer получен.")

    for sc_key in target_scenes:
        if sc_key not in SCENES:
            raise ValueError(f"Неизвестная сцена: {sc_key}")
        download_scene(sc_key, SCENES[sc_key], token, force=force)


if __name__ == "__main__":
    main()
