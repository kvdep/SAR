# -*- coding: utf-8 -*-
"""Автономный сервер Sentinel-1 SAR с GPU-ускорением.
Полностью инкапсулирован:
1. Использует единый реестр FilterRegistry (все 49 методов) для исполнения фильтров.
2. Использует единый реестр полигонов SCENES_REGISTRY и load_scene_rasters для загрузки данных.
3. Защищён по безопасности: привязка 127.0.0.1, локальный CORS, скрытие путей ОС, лимиты POST/stages/iter.

Запуск:
    python sar_server.py [порт, по умолчанию 8080]
"""

from __future__ import annotations

import base64
import io
import inspect
import json
import os
import sys
import time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch

# Подключение конфигурации и реестра
try:
    from .config import (
        ROOT_DIR, DATA_DIR, DATA_CACHE_DIR, PAPER_DIR, WEIGHTS_DIR,
        RESULTS_DIR, HTML_DIR, SCENES_REGISTRY, load_scene_rasters,
        get_available_temporal_keys,
    )
    from .filter_registry import (
        FilterRegistry, compute_metrics, array_to_png_base64, rgb_composite_base64,
    )
    import filters_suite  # noqa: F401
    import filters_proposed  # noqa: F401
    import filters_literature_315  # noqa: F401
    from .temporal_holdout import split_temporal_holdout
except ImportError:
    from config import (
        PAPER_DIR, HTML_DIR, SCENES_REGISTRY, load_scene_rasters,
        get_available_temporal_keys,
    )
    from filter_registry import (
        FilterRegistry, compute_metrics, array_to_png_base64, rgb_composite_base64,
    )
    import filters_suite  # noqa: F401
    import filters_proposed  # noqa: F401
    import filters_literature_315  # noqa: F401
    from temporal_holdout import split_temporal_holdout

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_POST_BYTES = 1 * 1024 * 1024  # 1 MiB
MAX_PIPELINE_STAGES = 12
_ITER_KWARG_CAPS: Dict[str, int] = {
    "n_iter": 100,
    "K": 100,
    "max_iter": 100,
    "n_admm": 50,
    "mc_samples": 16,
    "max_tiles": 16384,
}

# Псевдонимы коротких кодов интерфейса к идентификаторам FilterRegistry
ALIASES: Dict[str, str] = {
    "bxc": "boxcar",
    "med": "median",
    "lee": "lee",
    "enh_lee": "enhanced_lee",
    "kua": "kuan",
    "fro": "frost",
    "enh_fro": "enhanced_frost",
    "bil": "bilateral",
    "gmap": "gamma_map",
    "ftv": "joint_ftv",
    "res": "resnet",
    "mer": "mer_dense",
    "mer_dense": "mer_dense",
    "mer_cbam": "mer_cbam",
    "mer_res": "mer_res",
    "mer_base": "mer_base",
    "mer_blind": "mer_blind",
    "mer_gammamle": "mer_gammamle",
    "mer_extremedeep": "mer_extremedeep",
    "rst": "restormer",
    "rst_v2": "restormer",
    "yolo26": "yolo26_s",
    "yolo26_s": "yolo26_s",
    "yolo26_n": "yolo26_n",
    "rpca": "rpca_ialm",
    "rpca_s": "rpca_sparse",
}

BENCH_SPECS = {
    "vitale": {
        "raw": "Vitale_SAR_ResNet_p8_img0_256x256.png",
        "gt": "Vitale_SAR_ResNet_p8_img3_256x256.png",
    },
    "merlin": {
        "raw": "MERLIN_Dalsasso_p9_img0_512x512.png",
        "gt": None,
    },
    "restormer": {
        "raw": "Restormer_SAR_p4_img0_512x512.jpeg",
        "gt": None,
    },
    "sim2real": {
        "raw": "Sim2Real_2026_p6_img1_308x308.png",
        "gt": "Sim2Real_2026_p6_img0_308x308.png",
    },
}
BENCH_CACHE: Dict[str, Dict[str, Any]] = {}


def _ensure_bench_cache() -> Dict[str, Dict[str, Any]]:
    """Ленивая загрузка эталонов статей (без побочных эффектов при import)."""
    if BENCH_CACHE:
        return BENCH_CACHE
    for b_id, b_info in BENCH_SPECS.items():
        raw_p = os.path.join(PAPER_DIR, b_info["raw"])
        gt_p = os.path.join(PAPER_DIR, b_info["gt"]) if b_info["gt"] else None
        if os.path.exists(raw_p):
            raw_arr = np.array(Image.open(raw_p).convert("L")).astype(np.float32) / 255.0
            gt_arr = np.array(Image.open(gt_p).convert("L")).astype(np.float32) / 255.0 if (gt_p and os.path.exists(gt_p)) else None
            BENCH_CACHE[b_id] = {"raw": raw_arr, "gt": gt_arr}
    return BENCH_CACHE


_TEMPORAL_ARRAY_CACHE: Dict[str, Tuple[List[str], List[np.ndarray], List[np.ndarray]]] = {}


def load_pipeline_temporal_stack(
    scene_id: str,
    scene_spec: Any,
    season: str,
    current_vv: np.ndarray,
    current_vh: np.ndarray,
):
    """Оставляет следующий сезон вне фильтрационного стека как независимую ссылку Judge 2 (VV и VH)."""
    if scene_id not in _TEMPORAL_ARRAY_CACHE:
        names_init: List[str] = []
        stack_vv_init: List[np.ndarray] = []
        stack_vh_init: List[np.ndarray] = []
        season_file = getattr(scene_spec, "seasons_file", "")
        if season_file and os.path.exists(season_file):
            with np.load(season_file) as season_data:
                for name in ("winter", "spring", "summer", "autumn"):
                    key_vv, key_vh = f"{name}_vv", f"{name}_vh"
                    if key_vv in season_data and key_vh in season_data:
                        names_init.append(name)
                        stack_vv_init.append(season_data[key_vv].astype(np.float32))
                        stack_vh_init.append(season_data[key_vh].astype(np.float32))
        _TEMPORAL_ARRAY_CACHE[scene_id] = (names_init, stack_vv_init, stack_vh_init)

    # Копируем список имён, чтобы не мутировать _TEMPORAL_ARRAY_CACHE при нестандартных сезонах!
    cached_names, cached_vv, cached_vh = _TEMPORAL_ARRAY_CACHE[scene_id]
    names = list(cached_names)
    stack_vv = [arr.copy() for arr in cached_vv]
    stack_vh = [arr.copy() for arr in cached_vh]
    if season not in names:
        names.append(season)
        stack_vv.append(current_vv.astype(np.float32, copy=True))
        stack_vh.append(current_vh.astype(np.float32, copy=True))

    target_index = names.index(season)
    height, width = current_vv.shape
    aligned_vv: List[np.ndarray] = []
    aligned_vh: List[np.ndarray] = []
    for arr_vv, arr_vh in zip(stack_vv, stack_vh):
        if arr_vv.shape != (height, width):
            arr_vv = np.asarray(Image.fromarray(arr_vv).resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
            arr_vh = np.asarray(Image.fromarray(arr_vh).resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)
        aligned_vv.append(arr_vv)
        aligned_vh.append(arr_vh)
    aligned_vv[target_index] = current_vv.astype(np.float32, copy=True)
    aligned_vh[target_index] = current_vh.astype(np.float32, copy=True)
    input_names, reference_name = split_temporal_holdout(names, season)
    reference_vv = aligned_vv[names.index(reference_name)].copy() if reference_name is not None else None
    reference_vh = aligned_vh[names.index(reference_name)].copy() if reference_name is not None else None
    input_vv = [aligned_vv[names.index(name)] for name in input_names]
    input_vh = [aligned_vh[names.index(name)] for name in input_names]
    temporal_positions = [names.index(name) for name in input_names]
    input_target_index = input_names.index(season)
    return input_names, np.stack(input_vv), np.stack(input_vh), input_target_index, reference_vv, temporal_positions, reference_vh


def pipeline_requires_temporal_stack(stages: List[Any]) -> bool:
    """Проверяет сигнатуры выбранных стадий, чтобы spatial-only pipeline не считался по 4 датам."""
    for stage in stages:
        op = str(stage.get("op", "") if isinstance(stage, dict) else stage).strip().lower()
        filter_key = ALIASES.get(op, op)
        spec = FilterRegistry.list_all().get(filter_key)
        if spec is not None:
            params = inspect.signature(spec.func).parameters
            if "temporal_stack_vv" in params or "temporal_stack_vh" in params:
                return True
    return False


def _sanitize_stage_kwargs(raw_kw: Any) -> Dict[str, Any]:
    if not isinstance(raw_kw, dict):
        return {}
    clean: Dict[str, Any] = {}
    for k, v in raw_kw.items():
        ks = str(k)
        if ks in _ITER_KWARG_CAPS:
            try:
                v = max(1, min(int(v), _ITER_KWARG_CAPS[ks]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Некорректный числовой параметр '{ks}': {v!r}") from exc
        clean[ks] = v
    return clean


def execute_pipeline(
    im_vv: np.ndarray,
    im_vh: Optional[np.ndarray],
    stages: List[Any],
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    temporal_target_index: Optional[int] = None,
    temporal_positions: Optional[List[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Выполняет стадии; при неизвестном операторе явно выбрасывает ValueError (без молчаливого raw)."""
    if not isinstance(stages, list) or len(stages) > MAX_PIPELINE_STAGES:
        raise ValueError(f"stages должен быть списком длиной <= {MAX_PIPELINE_STAGES}")

    curr_vv = im_vv.copy()
    curr_vh = im_vh.copy() if im_vh is not None else im_vv.copy()
    stack_vv = np.asarray(temporal_stack_vv) if temporal_stack_vv is not None else None
    stack_vh = np.asarray(temporal_stack_vh) if temporal_stack_vh is not None else None
    if stack_vv is not None and stack_vv.ndim == 2:
        stack_vv = stack_vv[np.newaxis, ...]
    if stack_vh is not None and stack_vh.ndim == 2:
        stack_vh = stack_vh[np.newaxis, ...]
    if (stack_vv is None) != (stack_vh is None):
        raise ValueError("Для temporal_stack одновременно нужны VV и VH")
    if stack_vv is not None and (stack_vh is None or stack_vv.shape != stack_vh.shape or stack_vv.ndim != 3):
        raise ValueError("VV и VH temporal_stack должны иметь одинаковую форму (M, H, W)")
    if stack_vv is not None:
        if temporal_target_index is None:
            distances = [float(np.mean((frame.astype(np.float64) - curr_vv.astype(np.float64)) ** 2)) for frame in stack_vv]
            temporal_target_index = int(np.argmin(distances))
        if isinstance(temporal_target_index, bool) or int(temporal_target_index) != temporal_target_index:
            raise ValueError("temporal_target_index должен быть целым числом")
        if not 0 <= temporal_target_index < len(stack_vv):
            raise ValueError("temporal_target_index вне диапазона temporal_stack")
        temporal_target_index = int(temporal_target_index)
        positions = list(range(len(stack_vv))) if temporal_positions is None else list(temporal_positions)
        if len(positions) != len(stack_vv) or any(
            isinstance(value, bool) or int(value) != value or value < 0 for value in positions
        ):
            raise ValueError("temporal_positions должен содержать один неотрицательный целый индекс на каждый кадр")
    else:
        positions = []

    registry = FilterRegistry.list_all()
    for stage_idx, s in enumerate(stages):
        if isinstance(s, dict):
            op = str(s.get("op", "")).strip().lower()
            kw = _sanitize_stage_kwargs(s.get("kwargs", {}))
        else:
            op = str(s).strip().lower()
            kw = {}

        filter_key = ALIASES.get(op, op)
        if filter_key not in registry:
            raise ValueError(f"Неизвестный оператор фильтрации: '{op}'")

        spec = FilterRegistry.get(filter_key)
        if stack_vv is None:
            curr_vv, curr_vh = spec.execute(curr_vv, curr_vh, **kw)
        else:
            later_needs_temporal = pipeline_requires_temporal_stack(stages[stage_idx + 1 :])
            if not later_needs_temporal:
                stage_kwargs = {
                    **kw,
                    "temporal_stack_vv": stack_vv,
                    "temporal_stack_vh": stack_vh,
                    "temporal_target_index": temporal_target_index,
                    "temporal_positions": positions,
                }
                curr_vv, curr_vh = spec.execute(curr_vv, curr_vh, **stage_kwargs)
            else:
                next_vv: List[np.ndarray] = []
                next_vh: List[np.ndarray] = []
                for idx in range(len(stack_vv)):
                    source_vv = curr_vv if idx == temporal_target_index else stack_vv[idx]
                    source_vh = curr_vh if idx == temporal_target_index else stack_vh[idx]
                    stage_kwargs = {
                        **kw,
                        "temporal_stack_vv": stack_vv,
                        "temporal_stack_vh": stack_vh,
                        "temporal_target_index": idx,
                        "temporal_positions": positions,
                    }
                    out_vv, out_vh = spec.execute(source_vv, source_vh, **stage_kwargs)
                    next_vv.append(out_vv)
                    next_vh.append(out_vh)
                stack_vv = np.stack(next_vv)
                stack_vh = np.stack(next_vh)
                curr_vv = stack_vv[temporal_target_index]
                curr_vh = stack_vh[temporal_target_index]

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return curr_vv, curr_vh


def _public_scene_dict(sc: Any) -> Dict[str, Any]:
    """Возвращает публичные метаданные сцены без утечки абсолютных локальных путей файловой системы."""
    return {
        "scene_id": sc.scene_id,
        "title": sc.title,
        "desc": sc.desc,
        "center": sc.center,
        "zoom": sc.zoom,
        "bbox": sc.bbox,
        "seasons": get_available_temporal_keys(sc),
    }


def _allowed_cors_origin(origin: Optional[str]) -> Optional[str]:
    if not origin:
        return None
    if origin == "null":
        return "null"
    lower = origin.lower()
    if lower.startswith("http://localhost:") or lower.startswith("http://127.0.0.1:") or lower in ("http://localhost", "http://127.0.0.1"):
        return origin
    return None


class SARRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=HTML_DIR, **kwargs)

    def end_headers(self):
        origin = _allowed_cors_origin(self.headers.get("Origin"))
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        if self.path == "/api/filters":
            meta = FilterRegistry.get_metadata()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(meta, ensure_ascii=False).encode("utf-8"))
        elif self.path == "/api/scenes":
            scenes_data = {k: _public_scene_dict(sc) for k, sc in SCENES_REGISTRY.items()}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(scenes_data, ensure_ascii=False).encode("utf-8"))
        else:
            super().do_GET()

    def do_POST(self):
        if self.path not in ("/api/pipeline", "/api/custom_pipeline"):
            self.send_response(405)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "error", "message": "Method Not Allowed"}).encode("utf-8"))
            return

        t0 = time.perf_counter()
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            content_length = -1
        if content_length < 0 or content_length > MAX_POST_BYTES:
            self.send_response(413)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "error", "message": "Payload too large or invalid Content-Length"}).encode("utf-8"))
            return

        body = self.rfile.read(content_length).decode("utf-8")

        try:
            req = json.loads(body)
            if not isinstance(req, dict):
                raise ValueError("JSON тело должно быть объектом")
            mode = req.get("mode", "gis")
            target_id = req.get("target_id", "forest")
            season = req.get("season", "spring")
            stages = req.get("stages", ["FTV", "RES"])
            layer = req.get("layer", "rgb")

            if mode == "bench":
                bench_cache = _ensure_bench_cache()
                if target_id not in bench_cache:
                    raise ValueError(f"Неизвестный эталон: '{target_id}'. Доступны: {list(bench_cache.keys())}")
                b_data = bench_cache[target_id]
                im_raw = b_data["raw"]
                im_gt = b_data["gt"]

                if stages and stages != ["RAW"]:
                    filt_vv, _ = execute_pipeline(im_raw, im_raw, stages)
                else:
                    filt_vv = im_raw.copy()

                m = compute_metrics(im_raw, filt_vv, gt_lin=im_gt)
                norm = np.clip(filt_vv, 0.0, 1.0)
                u8 = (norm * 255.0).astype(np.uint8)
                buf = io.BytesIO()
                Image.fromarray(u8, mode="L").save(buf, format="PNG")
                b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                date_str = "Научный эталон (arXiv)"
            else:
                if target_id not in SCENES_REGISTRY:
                    raise ValueError(f"Неизвестный полигон: '{target_id}'. Доступны: {list(SCENES_REGISTRY.keys())}")

                sc = SCENES_REGISTRY[target_id]
                vv_in, vh_in, bbox, vv_gt, vh_gt = load_scene_rasters(sc, temporal_key=season)

                (temporal_names, temporal_vv, temporal_vh, temporal_target_index,
                 ref2_vv, temporal_positions, ref2_vh) = load_pipeline_temporal_stack(
                    target_id, sc, season, vv_in, vh_in
                )
                needs_temporal_stack = pipeline_requires_temporal_stack(stages)

                if stages and stages != ["RAW"]:
                    filt_vv, filt_vh = execute_pipeline(
                        vv_in, vh_in, stages,
                        temporal_stack_vv=temporal_vv if needs_temporal_stack else None,
                        temporal_stack_vh=temporal_vh if needs_temporal_stack else None,
                        temporal_target_index=temporal_target_index if needs_temporal_stack else None,
                        temporal_positions=temporal_positions if needs_temporal_stack else None,
                    )
                else:
                    filt_vv = vv_in.copy()
                    filt_vh = vh_in.copy()

                vv_db = 10.0 * np.log10(np.maximum(filt_vv, 1e-6))
                vh_db = 10.0 * np.log10(np.maximum(filt_vh, 1e-6))
                ratio_db = vv_db - vh_db

                if layer == "rgb":
                    b64 = rgb_composite_base64(vv_db, vh_db, ratio_db)
                elif layer == "ratio":
                    b64 = array_to_png_base64(ratio_db, 0.0, 20.0, cmap_name="viridis")
                elif layer == "res_ratio":
                    res_map = vv_in / np.maximum(filt_vv, 1e-6)
                    b64 = array_to_png_base64(res_map, 0.0, 2.5, cmap_name="coolwarm")
                elif layer == "res_db":
                    res_db = 10.0 * np.log10(np.maximum(vv_in / np.maximum(filt_vv, 1e-6), 1e-6))
                    b64 = array_to_png_base64(res_db, -6.0, 6.0, cmap_name="bwr")
                elif layer == "vh":
                    b64 = array_to_png_base64(vh_db, -32.0, -8.0)
                else:
                    b64 = array_to_png_base64(vv_db, -25.0, 0.0)

                m = compute_metrics(
                    vv_in, filt_vv,
                    gt_lin=(vv_gt if season == "spring" else None),
                    looks=4.4,
                    ref2_lin=ref2_vv,
                    raw_vh=vh_in,
                    filt_vh=filt_vh,
                    ref2_vh=ref2_vh,
                )
                date_str = f"Полигон: {sc.title} | Срез: {season}"

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            m["time_ms"] = elapsed_ms
            resp = {
                "status": "ok",
                "compute_time_ms": elapsed_ms,
                "target_id": target_id,
                "season": season,
                "date": date_str,
                "stages": stages,
                "layer": layer,
                "metrics": m,
                "img": b64,
            }

            def default_json(o):
                if isinstance(o, (np.floating, np.integer)):
                    return float(o)
                if isinstance(o, np.ndarray):
                    return o.tolist()
                return str(o)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp, default=default_json).encode("utf-8"))

        except ValueError as e:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "error", "message": str(e)}).encode("utf-8"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    port = 8080
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
        except ValueError:
            pass

    host = os.environ.get("SAR_BIND_HOST", "127.0.0.1")
    _ensure_bench_cache()
    httpd = HTTPServer((host, port), SARRequestHandler)
    print("=" * 70)
    print(f"[СЕРВЕР] Устройство: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    print(f"[СЕРВЕР] Готов к приему запросов: http://{host}:{port}/")
    print(f"[СЕРВЕР] Обслуживаемый каталог HTML: {HTML_DIR}")
    print(f"[СЕРВЕР] Доступные фильтры: {len(FilterRegistry.list_all())} алгоритмов")
    print("=" * 70)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
