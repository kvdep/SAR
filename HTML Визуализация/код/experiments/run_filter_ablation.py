# -*- coding: utf-8 -*-
"""Полный воспроизводимый sweep kwargs для Quegan–Yu и проектной MERLIN-модели.

Дизайн устраняет методические искажения:
- для MERLIN-сравнения по patch_size используется единый несмещённый кроп 128×128
  на всех 8 сценах (от 1×1 до 1024×1024 при overlap=0), а также полноразмерный
  срез 16..1280 с разделением zero-overlap и 12.5%-overlap;
- sweep overlap доведён до предела stride=1 (overlap=127 при patch=128 на 200×200
  и overlap=255 при patch=256 на 288×288) с max_tiles=100000 без пропусков;
- для Quegan–Yu тестируются все 4 сезона (winter, spring, summer, autumn) и окна
  от 1 до 8191 при строгом temporal holdout для эталона Судьи 2.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
PROJECT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from config import SCENES_REGISTRY, load_scene_rasters
from filter_registry import FilterRegistry, aggregate_judge1_summary, compute_metrics
import filters_proposed
import filters_suite
from temporal_holdout import split_temporal_holdout


QY_WINDOWS = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101, 201, 401, 801, 1023, 2047, 4095, 8191)
QY_TEMPORAL_COUNTS = (1, 2, 3, 4, 0)
SEASON_ORDER = ("winter", "spring", "summer", "autumn")
QY_SEASONS = SEASON_ORDER

MERLIN_FIXED128_PATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)
MERLIN_FULL_PATCHES = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280)
MERLIN_PROP_OVERLAP_PATCHES = (64, 96, 128, 192, 256, 384, 512, 768, 1024, 1280)
MERLIN_OVERLAPS_128 = (0, 1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 104, 112, 120, 124, 126, 127)
MERLIN_OVERLAPS_256 = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 232, 240, 248, 250, 252, 254, 255)

FIXED_CROP_128_SIZE = 128
OVERLAP128_CROP_SIZE = 200
OVERLAP256_CROP_SIZE = 288
MAX_TILES = 100000

SCENE_IDS = tuple(SCENES_REGISTRY.keys())
# Включаем непрерывный скор Судьи 1 (`judge1_score` в [0, 1]), долю валидных пикселей `valid_frac`
# (для контроля маскирования 1e-6 nodata) и кросс-поляризационную проверку VH (`vh_judge1_*`,
# `vh_bias_db`), чтобы выявлять утечку каналов VV->VH и деградацию второго канала при тюнинге.
METRIC_COLUMNS = (
    "judge1_status", "judge1_score", "judge1_bias_db", "judge1_var_ln_r", "judge1_psi1_target",
    "judge1_d_rho", "judge2_rmse_pct", "judge2_mse_ln", "looks_est", "enl", "epi",
    "bias_db", "ssi", "smpi", "ratio_var", "moran_i", "psnr", "ssim",
    "valid_frac", "vh_judge1_status", "vh_judge1_score", "vh_bias_db",
)
BASE_FIELDS = ("run_id", "git_commit", "device", "scene_id", "season", "scope")
QY_FIELDS = BASE_FIELDS + (
    "win", "temporal_count_requested", "temporal_count_used", "selected_seasons",
    "judge2_reference_season", "elapsed_seconds",
) + METRIC_COLUMNS
MERLIN_FIELDS = BASE_FIELDS + (
    "patch_size_requested", "overlap_requested", "crop_px", "stride_px",
    "tile_count_per_channel", "run_status", "elapsed_seconds",
) + METRIC_COLUMNS
SUMMARY_METRICS = (
    "judge1_score", "vh_judge1_score", "vh_bias_db",
    "judge2_rmse_pct", "judge2_mse_ln", "judge1_bias_db", "judge1_d_rho",
    "enl", "epi", "ssi", "smpi", "ratio_var", "moran_i", "psnr", "ssim", "elapsed_seconds",
)


def _merlin_configs() -> List[Tuple[str, int, int, int, int]]:
    """Возвращает упорядоченный список (scope, patch_size, overlap, crop_px, batch_size)."""
    configs: List[Tuple[str, int, int, int, int]] = []
    configs.extend(
        ("fixed_crop_128px_patch_sweep", patch, 0, FIXED_CROP_128_SIZE, 1024)
        for patch in MERLIN_FIXED128_PATCHES
    )
    configs.extend(
        ("full_scene_no_overlap", patch, 0, 0, 512)
        for patch in MERLIN_FULL_PATCHES
    )
    configs.extend(
        ("full_scene_proportional_overlap", patch, int(patch * 0.125), 0, 256)
        for patch in MERLIN_PROP_OVERLAP_PATCHES
    )
    configs.extend(
        ("overlap_sweep_200px_p128", 128, overlap, OVERLAP128_CROP_SIZE, 32)
        for overlap in MERLIN_OVERLAPS_128
    )
    configs.extend(
        ("overlap_sweep_288px_p256", 256, overlap, OVERLAP256_CROP_SIZE, 8)
        for overlap in MERLIN_OVERLAPS_256
    )
    return configs


def _run_id() -> str:
    return datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y%m%d_%H%M%S")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_DIR, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _temporary_path_for(path: str) -> str:
    output_dir = os.path.dirname(os.path.abspath(path))
    scratch_dir = os.environ.get("SAR_SCRATCH_DIR", output_dir)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(scratch_dir, exist_ok=True)
    if os.stat(output_dir).st_dev != os.stat(scratch_dir).st_dev:
        scratch_dir = output_dir
    fd, temporary_path = tempfile.mkstemp(prefix="sar_ablation_", suffix=".tmp", dir=scratch_dir)
    os.close(fd)
    return temporary_path


def _atomic_write_csv(path: str, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    temporary_path = _temporary_path_for(path)
    try:
        with open(temporary_path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _atomic_write_json(path: str, payload: Mapping[str, Any]) -> None:
    temporary_path = _temporary_path_for(path)
    try:
        with open(temporary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _persist_manifest(output_dir: str, latest_path: str, manifest: Mapping[str, Any]) -> None:
    """Сохраняет историю конкретного запуска и актуальный указатель на него."""
    _atomic_write_json(os.path.join(output_dir, "manifest.json"), manifest)
    _atomic_write_json(latest_path, manifest)


def _load_season_data(scene_id: str, target_season: str = "spring"):
    scene = SCENES_REGISTRY[scene_id]
    vv, vh, _, gt_vv, _ = load_scene_rasters(scene, temporal_key=target_season)
    with np.load(scene.seasons_file) as season_data:
        available_seasons = [name for name in SEASON_ORDER if f"{name}_vv" in season_data and f"{name}_vh" in season_data]
        if target_season not in available_seasons:
            raise ValueError(f"В сцене {scene_id} нет {target_season} в сезонном стеке")
        season_names, reference_season = split_temporal_holdout(available_seasons, target_season)
        temporal_positions = [available_seasons.index(name) for name in season_names]
        stack_vv = [season_data[f"{name}_vv"].astype(np.float32) for name in season_names]
        stack_vh = [season_data[f"{name}_vh"].astype(np.float32) for name in season_names]
        ref2_vv = season_data[f"{reference_season}_vv"].astype(np.float32) if reference_season else None
    if target_season not in season_names:
        raise ValueError(f"В сцене {scene_id} нет {target_season} в отфильтрованном стеке")
    if reference_season is not None and reference_season in season_names:
        raise AssertionError(f"Judge 2 reference {reference_season} также попала во вход для {scene_id}/{target_season}")
    if any(frame.shape != vv.shape for frame in stack_vv + stack_vh):
        raise ValueError(f"Сезонные кадры сцены {scene_id} не выровнены с {target_season}")
    if ref2_vv is not None and ref2_vv.shape != vv.shape:
        raise ValueError(f"Judge 2 reference сцены {scene_id} не выровнена с {target_season}")
    target_index = season_names.index(target_season)
    return (
        scene, vv.astype(np.float32), vh.astype(np.float32), gt_vv, ref2_vv,
        season_names, np.stack(stack_vv), np.stack(stack_vh), target_index,
        reference_season, temporal_positions,
    )


def _load_ref2_vh(scene: Any, reference_season: Optional[str], target_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """Загружает удержанный reference-кадр VH (temporal holdout) с защитой от missing/mock сцен."""
    if scene is None or reference_season is None:
        return None
    seasons_file = getattr(scene, "seasons_file", None)
    if not seasons_file or not os.path.exists(seasons_file):
        return None
    with np.load(seasons_file) as season_data:
        key = f"{reference_season}_vh"
        if key not in season_data:
            return None
        ref2_vh = season_data[key].astype(np.float32)
    if ref2_vh.shape != target_shape:
        raise ValueError(f"Judge 2 VH reference сцены {getattr(scene, 'scene_id', '?')} не выровнена: {ref2_vh.shape} != {target_shape}")
    return ref2_vh


def _load_spring_data(scene_id: str):
    return _load_season_data(scene_id, "spring")


def _crop_center(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape
    crop_h, crop_w = min(height, size), min(width, size)
    y0, x0 = (height - crop_h) // 2, (width - crop_w) // 2
    return image[y0:y0 + crop_h, x0:x0 + crop_w]


def _metric_values(
    raw: np.ndarray,
    filtered: np.ndarray,
    gt: Optional[np.ndarray],
    ref2: Optional[np.ndarray],
    raw_vh: Optional[np.ndarray] = None,
    filt_vh: Optional[np.ndarray] = None,
    ref2_vh: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    result = compute_metrics(
        raw, filtered, gt_lin=gt, looks=4.4, ref2_lin=ref2,
        raw_vh=raw_vh, filt_vh=filt_vh, ref2_vh=ref2_vh,
    )
    return {key: result.get(key) for key in METRIC_COLUMNS}


def _same_metric_values(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in METRIC_COLUMNS)


def _validate_merlin_source_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Проверяет полноту конфигураций на каждой сцене, отсутствие пропусков и единую provenance."""
    expected_configs = {(scope, patch, overlap, crop) for scope, patch, overlap, crop, _ in _merlin_configs()}
    rows_by_scene: Dict[str, List[Tuple[str, int, int, int]]] = defaultdict(list)
    for row in rows:
        if row.get("run_status", "OK") != "OK":
            raise ValueError(f"MERLIN source CSV содержит незавершенную или пропущенную строку: {row.get('run_status')}")
        try:
            config = (
                str(row["scope"]), int(row["patch_size_requested"]),
                int(row["overlap_requested"]), int(row["crop_px"]),
            )
        except (KeyError, TypeError, ValueError):
            raise ValueError("MERLIN source CSV содержит неполную запись конфигурации") from None
        rows_by_scene[str(row.get("scene_id", ""))].append(config)

    if set(rows_by_scene) != set(SCENE_IDS):
        raise ValueError("MERLIN source CSV содержит неполный набор сцен")
    for scene_id in SCENE_IDS:
        observed = rows_by_scene[scene_id]
        if len(observed) != len(set(observed)) or set(observed) != expected_configs:
            raise ValueError(f"MERLIN source CSV содержит пропуск или дубликат конфигурации: {scene_id}")

    commits_by_run: Dict[str, set[str]] = defaultdict(set)
    for row in rows:
        run_id, commit = row.get("run_id"), row.get("git_commit")
        if not run_id or not commit:
            raise ValueError("MERLIN source CSV содержит строку без run_id или git_commit")
        commits_by_run[str(run_id)].add(str(commit))
    if any(len(commits) != 1 for commits in commits_by_run.values()):
        raise ValueError("MERLIN source CSV содержит разные commit для одного run_id")
    provenance = [
        {"run_id": run_id, "git_commit": next(iter(commits))}
        for run_id, commits in sorted(commits_by_run.items())
    ]
    if len(provenance) != 1:
        raise ValueError("MERLIN source CSV смешивает разные запуски (provenance должна быть единой)")
    return {"provenance": provenance, **provenance[0]}


def _summarize(rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        group_key = tuple(row.get(key) for key in group_keys)
        groups[group_key].append(row)

    output: List[Dict[str, Any]] = []
    for group_key, items in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        completed = [item for item in items if item.get("run_status", "OK") == "OK"]
        status_counts: Dict[str, int] = defaultdict(int)
        for item in items:
            status_counts[str(item.get("judge1_status") or item.get("run_status"))] += 1
        statuses_for_agg = [
            str(item.get("judge1_status") or item.get("run_status") or "N/A")
            for item in (completed if completed else items)
        ]
        scores_for_agg = [
            float(item["judge1_score"])
            for item in completed
            if item.get("judge1_score") not in (None, "")
        ]
        # Агрегируем дискретный вердикт через aggregate_judge1_summary (MIXED при равенстве частот)
        # вместо лексикографического max, а непрерывное качество сохраняем в judge1_score_mean.
        agg_j1 = aggregate_judge1_summary(
            statuses_for_agg,
            scores=scores_for_agg if completed and len(scores_for_agg) == len(completed) else None,
        )
        record = dict(zip(group_keys, group_key))
        record.update({
            "scene_count": len({item.get("scene_id") for item in completed}),
            "completed_runs": len(completed),
            "skipped_runs": len(items) - len(completed),
            "judge1_status": agg_j1["judge1_status"],
            "judge1_pass_count": agg_j1["judge1_pass_count"] if completed else 0,
            "judge1_pass_rate": agg_j1["judge1_pass_rate"] if completed else None,
            "judge1_status_counts": json.dumps(status_counts, ensure_ascii=False, sort_keys=True),
        })
        for metric in SUMMARY_METRICS:
            values = []
            for item in completed:
                raw_value = item.get(metric)
                if raw_value is None or raw_value == "":
                    continue
                value = float(raw_value)
                if np.isfinite(value):
                    values.append(value)
            record[f"{metric}_mean"] = float(np.mean(values)) if values else None
            record[f"{metric}_median"] = float(np.median(values)) if values else None
            record[f"{metric}_std"] = float(np.std(values, ddof=0)) if values else None
        output.append(record)
    return output


def _write_qy_summary(output_dir: str, run_id: str, commit: str, device_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    groups = _summarize(rows, ("win", "temporal_count_requested", "temporal_count_used"))
    for record in groups:
        record.update({"season": "ALL"})
    seasonal_groups = _summarize(rows, ("season", "win", "temporal_count_requested", "temporal_count_used"))
    all_groups = groups + seasonal_groups
    for record in all_groups:
        record.update({"run_id": run_id, "git_commit": commit, "device": device_name, "scope": "full_scene"})
    fields = ("run_id", "git_commit", "device", "scope", "season", "win", "temporal_count_requested", "temporal_count_used",
              "scene_count", "completed_runs", "skipped_runs", "judge1_status", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts")
    fields += tuple(f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("mean", "median", "std"))
    _atomic_write_csv(os.path.join(output_dir, "quegan_yu_summary.csv"), all_groups, fields)


def _write_merlin_summary(output_dir: str, run_id: str, commit: str, device_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    groups = _summarize(rows, ("scope", "patch_size_requested", "overlap_requested", "crop_px", "stride_px"))
    for record in groups:
        record.update({"run_id": run_id, "git_commit": commit, "device": device_name})
    fields = ("run_id", "git_commit", "device", "scope", "patch_size_requested", "overlap_requested", "crop_px", "stride_px",
              "scene_count", "completed_runs", "skipped_runs", "judge1_status", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts")
    fields += tuple(f"{metric}_{stat}" for metric in SUMMARY_METRICS for stat in ("mean", "median", "std"))
    _atomic_write_csv(os.path.join(output_dir, "merlin_summary.csv"), groups, fields)


def run_qy_ablation(output_dir: str, run_id: str, commit: str, device_name: str) -> List[Dict[str, Any]]:
    spec = FilterRegistry.get("quegan_yu")
    rows: List[Dict[str, Any]] = []
    output_path = os.path.join(output_dir, "quegan_yu_detail.csv")
    for scene_number, scene_id in enumerate(SCENE_IDS, 1):
        for target_season in QY_SEASONS:
            (scene_obj, vv, vh, gt, ref2, season_names, stack_vv, stack_vh, target_index,
             reference_season, temporal_positions) = _load_season_data(scene_id, target_season)
            ref2_vh = _load_ref2_vh(scene_obj, reference_season, vv.shape)
            season_rows: List[Dict[str, Any]] = []
            for win in QY_WINDOWS:
                for requested_count in QY_TEMPORAL_COUNTS:
                    used_indices = filters_proposed._select_temporal_indices(
                        len(season_names), target_index, requested_count, temporal_positions
                    )
                    started = time.perf_counter()
                    out_vv, out_vh = spec.execute(
                        vv, vh, temporal_stack_vv=stack_vv, temporal_stack_vh=stack_vh,
                        temporal_target_index=target_index, temporal_positions=temporal_positions,
                        win=win, temporal_count=requested_count,
                    )
                    elapsed = time.perf_counter() - started
                    row = {
                        "run_id": run_id, "git_commit": commit, "device": device_name,
                        "scene_id": scene_id, "season": target_season, "scope": "full_scene",
                        "win": win, "temporal_count_requested": requested_count,
                        "temporal_count_used": len(used_indices),
                        "selected_seasons": ";".join(season_names[idx] for idx in used_indices),
                        "judge2_reference_season": reference_season,
                        "elapsed_seconds": elapsed,
                        **_metric_values(vv, out_vv, gt, ref2, raw_vh=vh, filt_vh=out_vh, ref2_vh=ref2_vh),
                    }
                    rows.append(row)
                    season_rows.append(row)

            one_date_rows = [row for row in season_rows if row["temporal_count_requested"] == 1]
            if any(not _same_metric_values(one_date_rows[0], row) for row in one_date_rows[1:]):
                raise AssertionError(f"QY: окно win меняет результат при temporal_count=1 для {scene_id}/{target_season}")
            if len(season_names) == 3:
                for win in QY_WINDOWS:
                    same_window = {
                        count: next(row for row in season_rows if row["win"] == win and row["temporal_count_requested"] == count)
                        for count in (3, 4, 0)
                    }
                    if not (
                        _same_metric_values(same_window[3], same_window[4])
                        and _same_metric_values(same_window[4], same_window[0])
                    ):
                        raise AssertionError(
                            f"QY: temporal_count 3, 4 и 0 должны совпадать при win={win} для {scene_id}/{target_season}"
                        )
        _atomic_write_csv(output_path, rows, QY_FIELDS)
        _write_qy_summary(output_dir, run_id, commit, device_name, rows)
        print(f"QY: сцена {scene_number}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)
    return rows


def run_merlin_ablation(output_dir: str, run_id: str, commit: str, device_name: str) -> List[Dict[str, Any]]:
    spec = FilterRegistry.get("mer_extremedeep")
    rows: List[Dict[str, Any]] = []
    output_path = os.path.join(output_dir, "merlin_detail.csv")
    warm_image = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
    spec.execute(warm_image, warm_image, patch_size=64, overlap=8, max_tiles=MAX_TILES)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    configs = _merlin_configs()
    for scene_number, scene_id in enumerate(SCENE_IDS, 1):
        (scene_obj, vv, vh, gt, ref2, _, _, _, _, reference_season, _) = _load_season_data(scene_id, "spring")
        ref2_vh = _load_ref2_vh(scene_obj, reference_season, vv.shape)
        for scope, patch_size, overlap, crop_size, batch_size in configs:
            input_vv = _crop_center(vv, crop_size) if crop_size else vv
            input_vh = _crop_center(vh, crop_size) if crop_size else vh
            input_gt = _crop_center(gt, crop_size) if crop_size and gt is not None else gt
            input_ref2 = _crop_center(ref2, crop_size) if crop_size and ref2 is not None else ref2
            input_ref2_vh = _crop_center(ref2_vh, crop_size) if crop_size and ref2_vh is not None else ref2_vh
            tile_count = filters_suite.estimate_dl_tile_count(input_vv.shape, patch_size, overlap)
            if tile_count > MAX_TILES:
                raise RuntimeError(
                    f"Конфигурация {scope} (patch={patch_size}, overlap={overlap}) требует {tile_count} тайлов > {MAX_TILES}"
                )
            started = time.perf_counter()
            out_vv, out_vh = spec.execute(
                input_vv, input_vh, patch_size=patch_size, overlap=overlap,
                max_tiles=MAX_TILES, batch_size=batch_size,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            row: Dict[str, Any] = {
                "run_id": run_id, "git_commit": commit, "device": device_name,
                "scene_id": scene_id, "season": "spring", "scope": scope,
                "patch_size_requested": patch_size, "overlap_requested": overlap,
                "crop_px": crop_size, "stride_px": patch_size - overlap,
                "tile_count_per_channel": tile_count,
                "run_status": "OK", "elapsed_seconds": elapsed,
            }
            row.update(_metric_values(
                input_vv, out_vv, input_gt, input_ref2,
                raw_vh=input_vh, filt_vh=out_vh, ref2_vh=input_ref2_vh,
            ))
            rows.append(row)

        _atomic_write_csv(output_path, rows, MERLIN_FIELDS)
        _write_merlin_summary(output_dir, run_id, commit, device_name, rows)
        print(f"MERLIN: сцена {scene_number}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)
    return rows


def main() -> None:
    run_id = _run_id()
    commit = _git_commit()
    device_name = str(filters_suite.device)
    if torch.cuda.is_available():
        device_name += f" ({torch.cuda.get_device_name(0)})"
    output_dir = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation", f"run_{run_id}")
    os.makedirs(output_dir, exist_ok=False)
    manifest_path = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation", "latest_run.json")
    manifest: Dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "git_commit": commit,
        "device": device_name,
        "output_dir": os.path.relpath(output_dir, PROJECT_DIR),
        "judge2_reference_policy": "next_available_season_excluded_from_temporal_filter_input",
        "q_y_settings": {
            "seasons": list(QY_SEASONS),
            "windows": list(QY_WINDOWS),
            "temporal_counts": list(QY_TEMPORAL_COUNTS),
        },
        "merlin_settings": {
            "fixed_crop_128_patches": list(MERLIN_FIXED128_PATCHES),
            "full_scene_patches": list(MERLIN_FULL_PATCHES),
            "full_scene_prop_overlap_patches": list(MERLIN_PROP_OVERLAP_PATCHES),
            "overlaps_p128": list(MERLIN_OVERLAPS_128),
            "overlaps_p256": list(MERLIN_OVERLAPS_256),
            "fixed_crop_128_px": FIXED_CROP_128_SIZE,
            "overlap128_crop_px": OVERLAP128_CROP_SIZE,
            "overlap256_crop_px": OVERLAP256_CROP_SIZE,
            "max_tiles_per_channel": MAX_TILES,
        },
        "scene_ids": list(SCENE_IDS),
    }
    _persist_manifest(output_dir, manifest_path, manifest)
    try:
        print(f"Эксперимент {run_id}; устройство: {device_name}; сцен: {len(SCENE_IDS)}", flush=True)
        qy_rows = run_qy_ablation(output_dir, run_id, commit, device_name)
        manifest["qy_rows"] = len(qy_rows)
        manifest["status"] = "qy_complete_merlin_running"
        _persist_manifest(output_dir, manifest_path, manifest)

        merlin_rows = run_merlin_ablation(output_dir, run_id, commit, device_name)
        manifest["merlin_rows"] = len(merlin_rows)
        manifest["merlin_provenance"] = _validate_merlin_source_rows(merlin_rows)["provenance"]
        manifest["status"] = "complete"
        _persist_manifest(output_dir, manifest_path, manifest)
        print(f"CSV: {output_dir}; QY строк={len(qy_rows)}, MERLIN строк={len(merlin_rows)}", flush=True)
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        _persist_manifest(output_dir, manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
