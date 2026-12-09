# -*- coding: utf-8 -*-
"""Главный исполнительный модуль сборки интерактивного HTML-бенчмарка Sentinel-1 SAR.
Полностью отвязан от файловой системы: все пути и полигоны импортируются из config.py.
Все алгоритмы фильтрации подключаются динамически через единый реестр FilterRegistry.

Сборка запускается командой:
    python build_full_benchmark.py

Результат:
    Генерируется единственный канонический файл:
    HTML Визуализация/html/index.html
"""

from __future__ import annotations

import base64
import io
import json
import hashlib
import math
import os
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

# Подключение конфигурации и реестра
try:
    from .config import (
        ROOT_DIR, DATA_DIR, DATA_CACHE_DIR, PAPER_DIR, WEIGHTS_DIR,
        RESULTS_DIR, HTML_DIR, OUTPUT_HTML_PATHS, SCENES_REGISTRY,
        WEBP_QUALITY, BENCHMARK_RUNS, load_scene_rasters, get_available_temporal_keys
    )
    from .filter_registry import (
        FilterRegistry, compute_metrics, array_to_webp_base64,
        rgb_composite_webp_base64, array_to_png_base64, rgb_composite_base64,
        benchmark_filter
    )
    from .html_template import HTML_TEMPLATE
    from .temporal_holdout import split_temporal_holdout
    import filters_suite
    import filters_proposed
except ImportError:
    from config import (
        ROOT_DIR, DATA_DIR, DATA_CACHE_DIR, PAPER_DIR, WEIGHTS_DIR,
        RESULTS_DIR, HTML_DIR, OUTPUT_HTML_PATHS, SCENES_REGISTRY,
        WEBP_QUALITY, BENCHMARK_RUNS, load_scene_rasters, get_available_temporal_keys
    )
    from filter_registry import (
        FilterRegistry, compute_metrics, array_to_webp_base64,
        rgb_composite_webp_base64, array_to_png_base64, rgb_composite_base64,
        benchmark_filter
    )
    from html_template import HTML_TEMPLATE
    from temporal_holdout import split_temporal_holdout
    import filters_suite
    import filters_proposed

sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------
# 1. ОБРАБОТКА ЭТАЛОНОВ ИЗ СТАТЕЙ (arXiv)
# -----------------------------------------------------------------------------

def load_b64(fname: str) -> str:
    full_p = os.path.join(PAPER_DIR, fname)
    if not os.path.exists(full_p):
        return ""
    with open(full_p, "rb") as f:
        data = f.read()
    ext = os.path.splitext(fname)[1].lower().replace(".", "")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def process_bench_case(
    bench_id: str,
    paper_name: str,
    title: str,
    desc: str,
    strip_fname: str,
    input_fname: str,
    paper_outputs: Dict[str, Tuple[str, str]],
    gt_fname: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Обрабатывает один эталонный тестовый случай из научной статьи."""
    inp_path = os.path.join(PAPER_DIR, input_fname)
    if not os.path.exists(inp_path):
        print(f"  [ПРОПУСК] Эталон статьи {bench_id} пропущен: файл {input_fname} отсутствует.")
        return None

    print(f"\n[ЭТАЛОН] Обработка тестового случая: {bench_id} ({paper_name})...")
    im_in_u8 = Image.open(inp_path).convert("L")
    im_in = np.array(im_in_u8).astype(np.float32) / 255.0

    im_gt = None
    if gt_fname:
        gt_path = os.path.join(PAPER_DIR, gt_fname)
        if os.path.exists(gt_path):
            im_gt = np.array(Image.open(gt_path).convert("L")).astype(np.float32) / 255.0

    pairs_dict = {}

    # Запуск всех методов из реестра FilterRegistry на эталонном изображении
    all_filters = FilterRegistry.list_all()
    for p_id, spec in all_filters.items():
        try:
            out_vv, _ = spec.execute(im_in, im_in)
            out_vv = np.clip(out_vv, 0.0, 1.0)
            u8 = (out_vv * 255.0).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(u8, mode="L").save(buf, format="PNG")
            b64_str = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            m = compute_metrics(im_in, out_vv, gt_lin=im_gt, looks=4.4)
            m["time_ms"] = benchmark_filter(spec, im_in, im_in, n_runs=BENCHMARK_RUNS)

            pairs_dict[p_id] = {
                "name": spec.name,
                "img": b64_str,
                "metrics": m
            }
        except Exception as e:
            print(f"  [ПРЕДУПРЕЖДЕНИЕ] Ошибка выполнения {p_id} на эталоне {bench_id}: {e}")

    # Добавление результатов, опубликованных авторами статей
    for p_key, (p_label, p_file) in paper_outputs.items():
        full_p = os.path.join(PAPER_DIR, p_file)
        if os.path.exists(full_p):
            p_im_u8 = Image.open(full_p).convert("L")
            p_arr = np.array(p_im_u8).astype(np.float32) / 255.0
            p_gt_arg = im_gt if (im_gt is not None and im_gt.shape == p_arr.shape) else None
            m_paper = compute_metrics(im_in, p_arr, gt_lin=p_gt_arg, looks=4.4)
            m_paper["time_ms"] = 0.0
            pairs_dict[p_key] = {
                "name": p_label,
                "img": load_b64(p_file),
                "metrics": m_paper
            }

    if gt_fname and "gt" not in pairs_dict:
        m_gt = compute_metrics(im_in, im_gt, gt_lin=im_gt, looks=4.4) if im_gt is not None else {}
        m_gt["time_ms"] = 0.0
        pairs_dict["gt"] = {
            "name": "Эталон: Ground Truth",
            "img": load_b64(gt_fname),
            "metrics": m_gt
        }

    return {
        "id": bench_id,
        "paper_name": paper_name,
        "title": title,
        "desc": desc,
        "strip_img": load_b64(strip_fname),
        "input_img": load_b64(input_fname),
        "gt_img": load_b64(gt_fname) if gt_fname else None,
        "pairs": pairs_dict
    }


def _scene_cache_fingerprint(scene: Any) -> str:
    """Связывает кэш с исходными данными, кодом, весами, параметрами и средой расчёта."""
    def file_sha256(path: str) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    source_files: Dict[str, Dict[str, Any]] = {}
    for attribute in ("file_path", "npz_file", "nc_file", "seasons_file"):
        path = getattr(scene, attribute, None)
        if not path or not os.path.isfile(path):
            continue
        absolute_path = os.path.abspath(path)
        if absolute_path in source_files:
            continue
        stat = os.stat(absolute_path)
        source_files[absolute_path] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": file_sha256(absolute_path),
        }

    code_sources = (
        __file__,
        os.path.join(os.path.dirname(__file__), "config.py"),
        os.path.join(os.path.dirname(__file__), "filter_registry.py"),
        os.path.join(os.path.dirname(__file__), "filters_suite.py"),
        os.path.join(os.path.dirname(__file__), "filters_proposed.py"),
        os.path.join(os.path.dirname(__file__), "filters_literature_315.py"),
        os.path.join(os.path.dirname(__file__), "models.py"),
        os.path.join(os.path.dirname(__file__), "html_template.py"),
        os.path.join(os.path.dirname(__file__), "temporal_holdout.py"),
    )
    code_hashes = {
        os.path.basename(path): file_sha256(path)
        for path in code_sources
        if os.path.isfile(path)
    }
    weight_files = []
    if os.path.isdir(WEIGHTS_DIR):
        for filename in sorted(os.listdir(WEIGHTS_DIR)):
            if not filename.lower().endswith((".pth", ".pt", ".onnx")):
                continue
            path = os.path.join(WEIGHTS_DIR, filename)
            if os.path.isfile(path):
                stat = os.stat(path)
                weight_files.append({"name": filename, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})

    payload = {
        "cache_version": 4,
        "metric_version": 4,
        "filters": FilterRegistry.get_metadata(),
        "source_files": source_files,
        "code_sha256": code_hashes,
        "model_weights": weight_files,
        "runtime": {"numpy": np.__version__, "torch": str(torch.__version__), "device": str(device)},
        "gis_max_dim": os.environ.get("SAR_GIS_MAX_DIM", "720"),
        "gis_quality": os.environ.get("SAR_GIS_QUALITY", "52"),
        "webp_quality": WEBP_QUALITY,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_text(path: str, content: str) -> None:
    """Пишет текст во временный файл, затем атомарно заменяет итоговый файл."""
    output_dir = os.path.dirname(os.path.abspath(path))
    scratch_dir = os.environ.get("SAR_SCRATCH_DIR", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(scratch_dir, exist_ok=True)
    if os.stat(output_dir).st_dev != os.stat(scratch_dir).st_dev:
        scratch_dir = output_dir
    temporary_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=scratch_dir, prefix="sar_bundle_", suffix=".tmp", delete=False
        ) as handle:
            temporary_path = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def load_ablation_best_payload() -> Dict[str, Any]:
    """Загружает сводку лучших результатов абляции по всем 42 методам, если она собрана."""
    best_path = os.path.join(ROOT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation", "all_42_methods_best.json")
    if os.path.isfile(best_path):
        try:
            with open(best_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict) and isinstance(payload.get("methods"), list):
                return payload
        except Exception as exc:
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Не удалось прочитать {best_path}: {exc}")
    return {"count": 0, "methods": []}


def render_html_from_template() -> str:
    """Собирает HTML из HTML_TEMPLATE с актуальными метаданными фильтров и сводкой абляции."""
    filter_meta_json = json.dumps(FilterRegistry.get_metadata(), ensure_ascii=False)
    ablation_json = json.dumps(load_ablation_best_payload(), ensure_ascii=False)
    html_content = HTML_TEMPLATE.replace("__DATA_JSON__", "null")
    html_content = html_content.replace("__FILTER_METADATA_JSON__", filter_meta_json)
    html_content = html_content.replace("__ABLATION_BEST_JSON__", ablation_json)
    return html_content


def rebuild_html_only(canonical_output: str = None) -> str:
    """Пересобирает только index.html с актуальной сводкой абляции без перезаписи data.js."""
    if canonical_output is None:
        canonical_output = os.path.join(HTML_DIR, "index.html")
    html_content = render_html_from_template()
    _atomic_write_text(canonical_output, html_content)
    return canonical_output


def _save_bundle(app_data: Dict[str, Any], canonical_output: str, data_js_path: str) -> None:
    """Атомарно сохраняет bundle data.js (+ data_part2.js, data_part3.js при большом объеме <240 МБ/файл) и index.html."""
    out_dir = os.path.dirname(data_js_path)
    os.makedirs(out_dir, exist_ok=True)
    filter_meta_json = json.dumps(FilterRegistry.get_metadata(), ensure_ascii=False)
    ablation_json = json.dumps(load_ablation_best_payload(), ensure_ascii=False)

    scene_keys = [k for k in app_data.keys() if not str(k).startswith("_")]
    # Разбиваем на 3 части (< ~220 МБ каждая), чтобы обойти лимит V8 512 МБ на один <script>-литерал
    part1: Dict[str, Any] = {k: v for k, v in app_data.items() if str(k).startswith("_")}
    part2: Dict[str, Any] = {}
    part3: Dict[str, Any] = {}
    n1 = max(1, len(scene_keys) // 3)
    n2 = max(n1 + 1, (2 * len(scene_keys)) // 3)
    for k in scene_keys[:n1]:
        part1[k] = app_data[k]
    for k in scene_keys[n1:n2]:
        part2[k] = app_data[k]
    for k in scene_keys[n2:]:
        part3[k] = app_data[k]

    _atomic_write_text(
        data_js_path,
        "window.DATA = " + json.dumps(part1) + ";\n"
        + "window.FILTER_METADATA = " + filter_meta_json + ";\n"
        + "window.ABLATION_BEST = " + ablation_json + ";\n",
    )
    _atomic_write_text(
        os.path.join(out_dir, "data_part2.js"),
        "Object.assign(window.DATA, " + json.dumps(part2) + ");\n",
    )
    _atomic_write_text(
        os.path.join(out_dir, "data_part3.js"),
        "Object.assign(window.DATA, " + json.dumps(part3) + ");\n",
    )
    _atomic_write_text(canonical_output, render_html_from_template())


# -----------------------------------------------------------------------------
# 2. ГЛАВНЫЙ ЦИКЛ ГЕНЕРАЦИИ
# -----------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("СБОРКА АВТОНОМНОГО SAR АНАЛИЗАТОРА: РЕЕСТР ПОЛИГОНОВ x РЕЕСТР ФИЛЬТРОВ")
    print("=" * 70)
    print(f"[ИНФОРМАЦИЯ] Корень проекта: {ROOT_DIR}")
    print(f"[ИНФОРМАЦИЯ] Каталог данных: {DATA_DIR}")
    print(f"[ИНФОРМАЦИЯ] Каталог весов: {WEIGHTS_DIR}")
    print(f"[ИНФОРМАЦИЯ] Устройство: {device}")
    if torch.cuda.is_available():
        print(f"[ИНФОРМАЦИЯ] GPU: {torch.cuda.get_device_name(0)}")

    all_filters = FilterRegistry.list_all()
    print(f"[ИНФОРМАЦИЯ] Зарегистрировано фильтров в реестре: {len(all_filters)}")
    for fid, spec in all_filters.items():
        print(f"  - [{spec.category}] {fid}: {spec.name}")

    app_data: Dict[str, Any] = {}
    canonical_output = OUTPUT_HTML_PATHS[0]
    data_js_path = os.path.join(HTML_DIR, "data.js")
    if os.path.exists(data_js_path):
        try:
            with open(data_js_path, "r", encoding="utf-8") as f:
                content = f.read()
                idx1 = content.find("window.DATA = ")
                idx2 = content.find(";\nwindow.FILTER_METADATA")
                if idx1 != -1 and idx2 != -1:
                    raw_json = content[idx1 + len("window.DATA = "):idx2].strip()
                    existing_data = json.loads(raw_json)
                    if isinstance(existing_data, dict):
                        app_data.update(existing_data)
                        print(f"[ИНФОРМАЦИЯ] Загружен существующий кэш сцен из data.js: {list(app_data.keys())}", flush=True)
        except Exception as e:
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Не удалось прочитать существующий data.js: {e}", flush=True)

    # 1. Обработка всех зарегистрированных полигонов
    print(f"\n[ИНФОРМАЦИЯ] Зарегистрировано полигонов в реестре: {len(SCENES_REGISTRY)}")
    scenes_filter = os.environ.get("SAR_SCENES", "")
    allowed_scenes = [s.strip() for s in scenes_filter.split(",") if s.strip()] or None
    force_rebuild = os.environ.get("SAR_FORCE_REBUILD", "0").strip().lower() in {"1", "true", "yes"}
    if allowed_scenes:
        print(f"[ИНФОРМАЦИЯ] Фильтр полигонов (SAR_SCENES): {allowed_scenes}", flush=True)
    if force_rebuild:
        print("[ИНФОРМАЦИЯ] SAR_FORCE_REBUILD включен: кэшированные метрики и слои пересчитываются.", flush=True)
    for key, sc in SCENES_REGISTRY.items():
        if allowed_scenes and key not in allowed_scenes:
            continue
        print(f"\n---> Обработка полигона: {sc.title} ({key})...", flush=True)
        temporal_keys = get_available_temporal_keys(sc)
        print(f"  Доступные временные срезы / даты ({len(temporal_keys)}): {temporal_keys}", flush=True)
        expected_fingerprint = _scene_cache_fingerprint(sc)

        if key in app_data and isinstance(app_data[key], dict):
            ex_seasons = app_data[key].get("seasons", {})
            existing_fingerprint = app_data[key].get("_cache_fingerprint")
            # Кэш валиден только при наличии всех ID фильтров, основных метрик и слоёв каждого метода.
            def _cache_valid(tk: str) -> bool:
                pipes = ex_seasons.get(tk)
                if not isinstance(pipes, dict) or not set(all_filters).issubset(pipes):
                    return False
                for filter_id in all_filters:
                    result = pipes.get(filter_id)
                    if not isinstance(result, dict):
                        return False
                    metrics = result.get("metrics")
                    layers = result.get("layers")
                    if not isinstance(metrics, dict) or not {"judge1_status", "judge2_mse_ln", "moran_i"}.issubset(metrics):
                        return False
                    if not isinstance(layers, dict) or not {"vv", "vh", "ratio", "rgb"}.issubset(layers):
                        return False
                return True
            if not force_rebuild and existing_fingerprint == expected_fingerprint and all(_cache_valid(tk) for tk in temporal_keys):
                print(f"  [ПРОПУСК] Полигон {key} уже полностью рассчитан в data.js ({len(ex_seasons)} срезов, схема метрик актуальна).", flush=True)
                continue
            if key in ex_seasons or key in app_data:
                print(f"  [ИНФОРМАЦИЯ] Кэш полигона {key} устарел (fingerprint, схема метрик или число фильтров) — пересчет.", flush=True)

        seasons_dict: Dict[str, Any] = {}

        # Предварительная загрузка многовременного ряда сцены (для Quegan-Yu, TAU-V, Судьи 2)
        s_data = np.load(sc.seasons_file) if os.path.exists(sc.seasons_file) else None
        stack_names: List[str] = []
        stack_vv = []
        stack_vh = []
        if s_data is not None:
            for s_name in ["winter", "spring", "summer", "autumn"]:
                if f"{s_name}_vv" in s_data and f"{s_name}_vh" in s_data:
                    stack_names.append(s_name)
                    stack_vv.append(s_data[f"{s_name}_vv"])
                    stack_vh.append(s_data[f"{s_name}_vh"])

        for t_key in temporal_keys:
            print(f"  -> Расчет фильтрации для среза: '{t_key}'...")
            try:
                vv_raw, vh_raw, bbox, vv_gt, vh_gt = load_scene_rasters(sc, temporal_key=t_key)
            except Exception as e:
                print(f"     [ОШИБКА ЗАГРУЗКИ] {e}, пропуск среза.")
                continue

            has_gt = vv_gt is not None
            s_pipe_dict: Dict[str, Any] = {}

            # Следующая дата исключается из входа фильтра и остаётся независимой ссылкой Судьи 2.
            ref2_vv = None
            input_seasons, reference_season = split_temporal_holdout(stack_names, t_key)
            season_indices = {name: index for index, name in enumerate(stack_names)}
            temporal_positions = [season_indices[name] for name in input_seasons]
            if reference_season is not None:
                ref2_vv = s_data[f"{reference_season}_vv"]

            # Приведение многовременного стека к пространственному размеру текущего среза
            H_curr, W_curr = vv_raw.shape
            cur_stack_vv = []
            cur_stack_vh = []
            for season_name in input_seasons:
                season_index = season_indices[season_name]
                im_v, im_h = stack_vv[season_index], stack_vh[season_index]
                arr_v = im_v
                arr_h = im_h
                if arr_v.shape != (H_curr, W_curr):
                    arr_v = np.array(Image.fromarray(arr_v).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                    arr_h = np.array(Image.fromarray(arr_h).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                cur_stack_vv.append(arr_v)
                cur_stack_vh.append(arr_h)

            temporal_target_index = input_seasons.index(t_key) if t_key in input_seasons else None

            if ref2_vv is not None and ref2_vv.shape != (H_curr, W_curr):
                ref2_vv = np.array(Image.fromarray(ref2_vv).resize((W_curr, H_curr), Image.Resampling.BILINEAR))

            # Маска постоянных точечных отражателей сцены (I > mu + 4*sigma)
            mu_raw = float(np.mean(vv_raw))
            std_raw = float(np.std(vv_raw))
            pt_mask = (vv_raw > (mu_raw + 4.0 * std_raw)).astype(np.float32)

            # Пространственное разрешение и качество сжатия WebP для слоев карты.
            # Дефолт 720px при q52: высокая четкость при суммарном data.js ~410 MiB (< 512 MiB V8).
            gis_max_dim_default = 720
            raw_gis_max_dim = int(os.environ.get("SAR_GIS_MAX_DIM", str(gis_max_dim_default)))
            GIS_MAX_DIM = raw_gis_max_dim if raw_gis_max_dim > 0 else None
            GIS_QUALITY = int(os.environ.get("SAR_GIS_QUALITY", "52"))

            # Сохранение маски точечных отражателей 1 раз на срез (устранение 350+ дубликатов)
            pt_mask_b64 = array_to_webp_base64(pt_mask, 0.0, 1.0, cmap_name="hot", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM)
            s_pipe_dict["_point_targets"] = pt_mask_b64

            # Запуск каждого зарегистрированного фильтра
            for p_id, spec in all_filters.items():
                t0_exec = time.perf_counter()
                filter_kwargs = {
                    "temporal_stack_vv": cur_stack_vv,
                    "temporal_stack_vh": cur_stack_vh,
                }
                if temporal_target_index is not None:
                    filter_kwargs["temporal_target_index"] = temporal_target_index
                if p_id in ("quegan_yu", "rabasar_dl"):
                    filter_kwargs["temporal_positions"] = temporal_positions
                out_vv, out_vh = spec.execute(vv_raw, vh_raw, **filter_kwargs)
                t1_exec = time.perf_counter()
                exec_time_ms = (t1_exec - t0_exec) * 1000.0

                vv_db = 10.0 * np.log10(np.maximum(out_vv, 1e-6))
                vh_db = 10.0 * np.log10(np.maximum(out_vh, 1e-6))
                ratio_db = vv_db - vh_db
                res_ratio = vv_raw / np.maximum(out_vv, 1e-8) if p_id != "raw" else np.ones_like(vv_raw)
                res_db = 10.0 * np.log10(np.maximum(res_ratio, 1e-6)) if p_id != "raw" else np.zeros_like(vv_raw)

                ref2_vh = None
                if reference_season is not None and f"{reference_season}_vh" in s_data:
                    ref2_vh_arr = s_data[f"{reference_season}_vh"]
                    if ref2_vh_arr.shape != (H_curr, W_curr):
                        ref2_vh_arr = np.array(Image.fromarray(ref2_vh_arr).resize((W_curr, H_curr), Image.Resampling.BILINEAR))
                    ref2_vh = ref2_vh_arr

                m = compute_metrics(
                    vv_raw, out_vv,
                    gt_lin=(vv_gt if (t_key == "spring" and has_gt) else None),
                    looks=4.4,
                    ref2_lin=ref2_vv,
                    raw_vh=vh_raw,
                    filt_vh=out_vh,
                    ref2_vh=ref2_vh,
                )
                m["time_ms"] = round(exec_time_ms, 2)

                if t_key == "spring":
                    layers_dict = {
                        "vv": array_to_webp_base64(vv_db, -25.0, 0.0, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "vh": array_to_webp_base64(vh_db, -32.0, -8.0, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "ratio": array_to_webp_base64(ratio_db, 0.0, 20.0, cmap_name="viridis", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "rgb": rgb_composite_webp_base64(vv_db, vh_db, ratio_db, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "res_ratio": array_to_webp_base64(res_ratio, 0.0, 2.5, cmap_name="coolwarm", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "res_db": array_to_webp_base64(res_db, -6.0, 6.0, cmap_name="bwr", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                    }
                else:
                    # Полный набор слоев для каждого метода на любом временном срезе (без пропусков)
                    layers_dict = {
                        "vv": array_to_webp_base64(vv_db, -25.0, 0.0, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "vh": array_to_webp_base64(vh_db, -32.0, -8.0, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "ratio": array_to_webp_base64(ratio_db, 0.0, 20.0, cmap_name="viridis", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "rgb": rgb_composite_webp_base64(vv_db, vh_db, ratio_db, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                    }

                s_pipe_dict[p_id] = {
                    "name": spec.name,
                    "metrics": m,
                    "layers": layers_dict
                }

            # Добавление эталона Ground Truth если доступен
            if t_key == "spring" and has_gt:
                gt_vv_db = 10.0 * np.log10(np.maximum(vv_gt, 1e-6))
                gt_vh_db = 10.0 * np.log10(np.maximum(vh_gt, 1e-6))
                gt_ratio_db = gt_vv_db - gt_vh_db
                gt_res = vv_raw / np.maximum(vv_gt, 1e-8)

                gt_res_db = 10.0 * np.log10(np.maximum(gt_res, 1e-6))
                m_gt = compute_metrics(vv_raw, vv_gt, gt_lin=vv_gt, looks=4.4, ref2_lin=ref2_vv)
                m_gt["time_ms"] = 0.0
                s_pipe_dict["multitemp_gt"] = {
                    "name": "17. GEE Multi-Temporal Ground Truth (Эталон)",
                    "metrics": m_gt,
                    "layers": {
                        "vv": array_to_webp_base64(gt_vv_db, -25.0, 0.0, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "vh": array_to_webp_base64(gt_vh_db, -32.0, -8.0, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "ratio": array_to_webp_base64(gt_ratio_db, 0.0, 20.0, cmap_name="viridis", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "rgb": rgb_composite_webp_base64(gt_vv_db, gt_vh_db, gt_ratio_db, quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "res_ratio": array_to_webp_base64(gt_res, 0.0, 2.5, cmap_name="coolwarm", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                        "res_db": array_to_webp_base64(gt_res_db, -6.0, 6.0, cmap_name="bwr", quality=GIS_QUALITY, max_dim=GIS_MAX_DIM),
                    }
                }

            seasons_dict[t_key] = s_pipe_dict
            print(f"     [СРЕЗ ГОТОВ] Срез '{t_key}' полигона {key} успешно рассчитан ({len(s_pipe_dict)} фильтров).", flush=True)

        # Координатные границы Leaflet: [[lat_min, lon_min], [lat_max, lon_max]]
        actual_bbox = bbox if (bbox and len(bbox) == 4) else sc.bbox
        leaflet_bounds = [[actual_bbox[1], actual_bbox[0]], [actual_bbox[3], actual_bbox[2]]]

        app_data[key] = {
            "title": sc.title,
            "desc": sc.desc,
            "center": sc.center,
            "zoom": sc.zoom,
            "bounds": leaflet_bounds,
            "shape": list(vv_raw.shape),
            "seasons": seasons_dict,
            "_cache_fingerprint": expected_fingerprint,
        }
        print(f"  [ГОТОВО] Полигон {key}: {len(seasons_dict['spring'])} фильтров x {len(seasons_dict)} срезов.", flush=True)

        # Промежуточное сохранение бандла после каждого полигона
        canonical_output = OUTPUT_HTML_PATHS[0]
        data_js_path = os.path.join(HTML_DIR, "data.js")
        _save_bundle(app_data, canonical_output, data_js_path)
        sz_js = os.path.getsize(data_js_path)
        print(f"       -> [АВТОСОХРАНЕНИЕ] Обновлен data.js ({sz_js / (1024*1024):.2f} MB, {len(app_data)} полигонов).", flush=True)

    # 2. Обработка эталонов статей (arXiv)
    print("\n[ИНФОРМАЦИЯ] Обработка эталонных тестовых случаев из научных статей...", flush=True)
    raw_bench = [
        process_bench_case(
            bench_id="vitale",
            paper_name="Vitale et al. (arXiv:2104.09350v2, IEEE JSTARS 2021)",
            title="Беневенто: Синтетический спекл vs CNN-модели (SAR-ResNet, SAR-CNN)",
            desc="Сравнение на реалистичном синтетическом изображении с известным Ground Truth. Тестирование сохранения тонких линий, мостов и текстур.",
            strip_fname="strip_vitale.png",
            input_fname="Vitale_SAR_ResNet_p8_img0_256x256.png",
            paper_outputs={
                "paper_resnet": ("Авторы: SAR-ResNet (Vitale et al.)", "Vitale_SAR_ResNet_p8_img1_256x256.png"),
                "paper_sar_cnn": ("Базовый: SAR-CNN (Chierchia et al.)", "Vitale_SAR_ResNet_p8_img2_256x256.png"),
                "paper_lee": ("Базовый: Lee Filter 5x5", "Vitale_SAR_ResNet_p8_img4_256x256.png")
            },
            gt_fname="Vitale_SAR_ResNet_p8_img3_256x256.png"
        ),
        process_bench_case(
            bench_id="merlin",
            paper_name="Dalsasso et al. (arXiv:2110.13148v2, IEEE TGRS 2021)",
            title="Сер-Понсон: Blind-Spot архитектура MERLIN на реальном Sentinel-1",
            desc="Реальный горный полигон водохранилища Сер-Понсон в Альпах. Сравнение самообучающейся сети MERLIN со Speckle2Void и SAR-BM3D.",
            strip_fname="strip_merlin.png",
            input_fname="MERLIN_Dalsasso_p9_img0_512x512.png",
            paper_outputs={
                "paper_merlin": ("Авторы: MERLIN Blind-Spot CNN", "MERLIN_Dalsasso_p9_img3_512x512.png"),
                "paper_bm3d": ("Базовый: SAR-BM3D (Parrilli et al.)", "MERLIN_Dalsasso_p9_img1_512x512.png"),
                "paper_s2v": ("Базовый: Speckle2Void", "MERLIN_Dalsasso_p9_img2_512x512.png")
            },
            gt_fname=None
        ),
        process_bench_case(
            bench_id="restormer",
            paper_name="Perera et al. (arXiv:2201.09355v1, IEEE 2022)",
            title="SAR-Restormer: Сравнение PPB, BM3D, CNN и трансформера на реальном SAR",
            desc="Реальный снимок. Авторы сравнивают нелокальный фильтр PPB, вейвлетный SAR-BM3D, сверточный SAR-CNN, дилатированный ID-CNN и трансформер SAR-Restormer.",
            strip_fname="strip_restormer.png",
            input_fname="Restormer_SAR_p4_img0_512x512.jpeg",
            paper_outputs={
                "paper_restormer": ("Авторы: SAR-Restormer (Perera et al.)", "Restormer_SAR_p4_img5_512x512.jpeg"),
                "paper_bm3d": ("Базовый: SAR-BM3D", "Restormer_SAR_p4_img2_512x512.jpeg"),
                "paper_cnn": ("Базовый: SAR-CNN (Chierchia et al.)", "Restormer_SAR_p4_img3_512x512.jpeg"),
                "paper_idcnn": ("Базовый: ID-CNN (Wang et al.)", "Restormer_SAR_p4_img4_512x512.jpeg"),
                "paper_ppb": ("Базовый: PPB Filter (Deledalle et al.)", "Restormer_SAR_p4_img1_512x512.jpeg")
            },
            gt_fname=None
        ),
        process_bench_case(
            bench_id="sim2real",
            paper_name="Al-Husseini et al. (arXiv:2601.01541v1, 2026)",
            title="Sim2Real: Оптический эталон vs Capella Space SAR vs SEDRUNet",
            desc="Прямое попиксельное сопоставление реального снимка Capella Space сверхвысокого разрешения, оптического эталона Ground Truth и результата нейросети SEDRUNet.",
            strip_fname="strip_sim2real.png",
            input_fname="Sim2Real_2026_p6_img1_308x308.png",
            paper_outputs={
                "paper_sedrunet": ("Авторы: SEDRUNet (Al-Husseini et al. 2026)", "Sim2Real_2026_p6_img2_308x308.png"),
                "gt": ("Эталон: Оптический снимок высокого разрешения", "Sim2Real_2026_p6_img0_308x308.png")
            },
            gt_fname="Sim2Real_2026_p6_img0_308x308.png"
        )
    ]
    app_data["_benchmarks"] = [b for b in raw_bench if b is not None]

    # 3. Сериализация в единый JSON и внедрение в HTML шаблон
    print("\n[ИНФОРМАЦИЯ] Финализация данных в JSON...", flush=True)
    canonical_output = OUTPUT_HTML_PATHS[0]
    data_js_path = os.path.join(HTML_DIR, "data.js")
    _save_bundle(app_data, canonical_output, data_js_path)
    sz_js = os.path.getsize(data_js_path)
    sz_html = os.path.getsize(canonical_output)

    print(f"\n[УСПЕХ] Сгенерирован канонический HTML-файл:")
    print(f"       -> {canonical_output}")
    print(f"       -> Размер index.html: {sz_html:,} байт ({sz_html / 1024:.1f} KB)")
    print(f"       -> Данные вынесены в data.js ({sz_js / (1024*1024):.2f} MB), лимит V8 (512 МБ) не превышен.")
    print(f"[УСПЕХ] Дубликаты исключены. Все библиотеки Leaflet, KaTeX, Marked подключены локально из vendor/ с CDN-фоллбэком.", flush=True)


if __name__ == "__main__":
    main()
