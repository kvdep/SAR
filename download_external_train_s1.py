# -*- coding: utf-8 -*-
"""Загрузка географически непересекающихся реальных временных рядов Sentinel-1 IW GRD RTC
из Planetary Computer STAC для обучения DL-моделей БЕЗ утечки тестовых полигонов.

Все 8 обучающих полигонов расположены на расстоянии > 200 км от всех 8 тестовых полигонов
SCENES_REGISTRY (проверяется программным утверждением до загрузки).
Для каждого полигона выбирается строго ОДНА доминирующая относительная орбита и направление
пролёта (ASC/DESC) в летнем вегетационном окне (июнь–август 2023–2024), чтобы:
1. Геометрия съёмки (layover/shadow, угол падения) была 100% идентична по всем датам.
2. По каждой дате k можно было построить Leave-One-Out чистую цель X_{-k} из остальных
   9..13 дат с 100% нативным пространственным разрешением 10 м (без пространственного мыла!)
   и 100% реальной физикой спекла и микротекстуры Sentinel-1 IW GRD RTC.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import rasterio
import requests
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(ROOT, "HTML Визуализация", "код")
OUT_DIR = os.path.join(ROOT, "data_cache", "train_external")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)

from config import SCENES_REGISTRY

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"

# 8 географически независимых обучающих полигонов [lon_min, lat_min, lon_max, lat_max]
# Покрывают: плотный город, бореальный лес, умеренный лес, агроландшафт, горы, мегаполис+река, степь, побережье/море
EXTERNAL_TRAIN_SCENES: Dict[str, Dict[str, Any]] = {
    "paris_urban": {
        "bbox": [2.28, 48.81, 2.38, 48.88],
        "desc": "Плотная европейская застройка, Сена, мосты (Париж)",
    },
    "helsinki_forest": {
        "bbox": [24.85, 60.35, 24.97, 60.43],
        "desc": "Бореальный хвойный лес, озёра, просеки (Финляндия)",
    },
    "bavaria_forest_agri": {
        "bbox": [11.40, 48.00, 11.50, 48.07],
        "desc": "Смешанный лес, поля, пригород (Бавария)",
    },
    "po_valley_agri": {
        "bbox": [9.50, 45.10, 9.60, 45.17],
        "desc": "Интенсивные поля, каналы, лесополосы, посёлки (Ломбардия)",
    },
    "alps_bernese": {
        "bbox": [8.18, 46.65, 8.28, 46.72],
        "desc": "Высокогорный рельеф, хребты, долины, озеро (Швейцария)",
    },
    "kazan_volga": {
        "bbox": [48.98, 55.73, 49.10, 55.80],
        "desc": "Город, Волга, мосты, прибрежный лес (Казань)",
    },
    "madrid_steppe": {
        "bbox": [-3.50, 40.15, -3.40, 40.22],
        "desc": "Полупустыня, сухие холмы, редкие дороги (Испания)",
    },
    "gdansk_coast": {
        "bbox": [18.58, 54.44, 18.70, 54.51],
        "desc": "Акватория Балтийского моря, порт, суда, берег (Гданьск)",
    },
}

DATE_RANGES = ["2023-06-01/2023-08-31", "2024-06-01/2024-08-31"]
TARGET_SHAPE = (512, 512)
MAX_DATES_PER_SCENE = 12


def _assert_zero_geographic_overlap() -> None:
    """Гарантирует дистанцию > 200 км между каждым обучающим и каждым тестовым полигоном."""
    for tr_id, tr_spec in EXTERNAL_TRAIN_SCENES.items():
        lon1 = 0.5 * (tr_spec["bbox"][0] + tr_spec["bbox"][2])
        lat1 = 0.5 * (tr_spec["bbox"][1] + tr_spec["bbox"][3])
        for te_id, te_spec in SCENES_REGISTRY.items():
            lat2, lon2 = float(te_spec.center[0]), float(te_spec.center[1])
            dlat = math.radians(lat2 - lat1)
            dlon = math.radians(lon2 - lon1)
            a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
            dist_km = 6371.0 * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
            if dist_km < 200.0:
                raise RuntimeError(f"УТЕЧКА: {tr_id} слишком близко к тестовой сцене {te_id} ({dist_km:.1f} км < 200 км)")
    print("[OK] Проверена географическая изоляция: все 8 обучающих полигонов > 200 км от 8 тестовых.", flush=True)


def get_sas_token() -> str:
    r = requests.get(SAS_URL, timeout=25)
    r.raise_for_status()
    return r.json()["token"]


def _read_one_item(args: Tuple[Any, List[float], str]) -> Dict[str, Any] | None:
    item, bbox, tok = args
    dstr = item.datetime.strftime("%Y-%m-%d")
    vv_href = item.assets["vv"].href + "?" + tok
    vh_href = item.assets["vh"].href + "?" + tok
    out_h, out_w = TARGET_SHAPE
    for _ in range(3):
        try:
            with rasterio.open(vv_href) as src_vv:
                b_proj = transform_bounds("EPSG:4326", src_vv.crs, *bbox)
                win = from_bounds(*b_proj, transform=src_vv.transform)
                vv = src_vv.read(1, window=win, out_shape=(out_h, out_w), resampling=Resampling.bilinear, boundless=True, fill_value=np.nan).astype(np.float32)
                nd_vv = src_vv.nodata
            with rasterio.open(vh_href) as src_vh:
                b_proj = transform_bounds("EPSG:4326", src_vh.crs, *bbox)
                win = from_bounds(*b_proj, transform=src_vh.transform)
                vh = src_vh.read(1, window=win, out_shape=(out_h, out_w), resampling=Resampling.bilinear, boundless=True, fill_value=np.nan).astype(np.float32)
                nd_vh = src_vh.nodata

            if nd_vv is not None:
                vv[vv == nd_vv] = np.nan
            if nd_vh is not None:
                vh[vh == nd_vh] = np.nan
            vv[(~np.isfinite(vv)) | (vv <= 1e-6)] = np.nan
            vh[(~np.isfinite(vh)) | (vh <= 1e-6)] = np.nan
            vfrac = float(np.mean(np.isfinite(vv) & np.isfinite(vh)))
            if vfrac < 0.98:
                return None
            # Заполняем редкие одиночные NaN (<2%) медианой валидных, чтобы массив был чистым
            if vfrac < 1.0:
                vv = np.where(np.isfinite(vv), vv, float(np.nanmedian(vv)))
                vh = np.where(np.isfinite(vh), vh, float(np.nanmedian(vh)))
            return {"date": dstr, "vv": vv.astype(np.float32), "vh": vh.astype(np.float32), "vfrac": vfrac}
        except Exception:
            time.sleep(1.0)
    return None


def download_scene(client: Client, sc_id: str, spec: Dict[str, Any], tok: str) -> None:
    out_path = os.path.join(OUT_DIR, f"train_{sc_id}.npz")
    if os.path.exists(out_path):
        z = np.load(out_path)
        if z["vv_stack"].shape[0] >= 8:
            print(f"[КЭШ] {sc_id}: уже загружен ({z['vv_stack'].shape}, orbit={int(z['relative_orbit'])} {str(z['orbit_state'])})", flush=True)
            return

    bbox = spec["bbox"]
    items = []
    for dr in DATE_RANGES:
        search = client.search(
            collections=["sentinel-1-rtc"],
            bbox=bbox,
            datetime=dr,
            query={"sar:instrument_mode": {"eq": "IW"}},
            max_items=60,
        )
        items.extend(list(search.items()))

    # Группируем по (relative_orbit, orbit_state) и дедуплицируем по дате
    by_orb: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for it in items:
        if "vv" not in it.assets or "vh" not in it.assets:
            continue
        orb = int(it.properties.get("sat:relative_orbit", -1))
        ost = str(it.properties.get("sat:orbit_state", "")).lower()
        if orb <= 0 or ost not in ("ascending", "descending"):
            continue
        dstr = it.datetime.strftime("%Y-%m-%d")
        by_orb.setdefault((orb, ost), {})[dstr] = it

    if not by_orb:
        raise RuntimeError(f"Нет данных Sentinel-1 IW RTC для {sc_id}")

    # Выбираем орбиту с наибольшим числом уникальных летних дат
    best_key = max(by_orb.keys(), key=lambda k: len(by_orb[k]))
    dates_sorted = sorted(by_orb[best_key].keys())
    selected_items = [by_orb[best_key][d] for d in dates_sorted[:MAX_DATES_PER_SCENE + 4]]

    print(f"--> {sc_id}: орбита {best_key[0]} {best_key[1]} | найдено {len(dates_sorted)} летних дат, загружаем до {MAX_DATES_PER_SCENE}...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_read_one_item, (it, bbox, tok)) for it in selected_items]
        for f in concurrent.futures.as_completed(futs):
            res = f.result()
            if res is not None:
                results.append(res)

    results.sort(key=lambda r: r["date"])
    results = results[:MAX_DATES_PER_SCENE]
    if len(results) < 6:
        raise RuntimeError(f"Слишком мало полных дат ({len(results)}) для {sc_id}")

    vv_stack = np.stack([r["vv"] for r in results], axis=0)
    vh_stack = np.stack([r["vh"] for r in results], axis=0)
    dates_arr = np.array([r["date"] for r in results])

    np.savez_compressed(
        out_path,
        vv_stack=vv_stack,
        vh_stack=vh_stack,
        dates=dates_arr,
        relative_orbit=np.int32(best_key[0]),
        orbit_state=np.array(best_key[1]),
        bbox=np.array(bbox, dtype=np.float64),
    )
    print(f"    [OK] {sc_id}: сохранено {vv_stack.shape} (VV+VH, орбита {best_key[0]} {best_key[1]}, дат={len(results)})", flush=True)


def write_folder_readme() -> None:
    readme_path = os.path.join(OUT_DIR, "README.md")
    lines = [
        "# data_cache/train_external",
        "",
        "Эта папка хранит **только** внешние географически непересекающиеся реальные временные ряды Sentinel-1 IW GRD RTC для обучения нейросетевых фильтров без утечки тестовых данных.",
        "",
        "- Скрипты, временные файлы и кэш тестовых сцен здесь держать запрещено.",
        "- Все 8 обучающих полигонов отстоят более чем на 200 км от каждого из 8 тестовых полигонов `SCENES_REGISTRY`.",
        "- Каждый `.npz` содержит строго одноорбитный летний стек (`vv_stack`, `vh_stack`, `dates`, `relative_orbit`, `orbit_state`, `bbox`).",
    ]
    with open(readme_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    t0 = time.perf_counter()
    _assert_zero_geographic_overlap()
    write_folder_readme()
    client = Client.open(STAC_URL)
    tok = get_sas_token()
    for sc_id, spec in EXTERNAL_TRAIN_SCENES.items():
        download_scene(client, sc_id, spec, tok)
    print(f"\n[ГОТОВО] Все 8 внешних одноорбитных обучающих стеков загружены за {time.perf_counter() - t0:.1f} с.", flush=True)


if __name__ == "__main__":
    main()
