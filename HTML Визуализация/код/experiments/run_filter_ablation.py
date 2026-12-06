# -*- coding: utf-8 -*-
"""Полный воспроизводимый sweep kwargs для Quegan–Yu и проектной MERLIN-модели."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple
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
from filter_registry import FilterRegistry, compute_metrics
import filters_proposed
import filters_suite
from temporal_holdout import split_temporal_holdout


QY_WINDOWS = (1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101, 201, 401, 801, 1023, 2047, 4095)
QY_TEMPORAL_COUNTS = (1, 2, 3, 4, 0)
MERLIN_FULL_PATCHES = (64, 96, 128, 192, 256, 384, 512, 768, 1024)
MERLIN_MICRO_PATCHES = (1, 2, 3, 4, 5, 6, 7)
MERLIN_SMALL_PATCHES = (8, 16, 24, 32, 48)
MERLIN_OVERLAPS = (0, 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 224, 230, 240, 248, 250, 252, 254, 255)
MICRO_CROP_SIZE = 32
SMALL_CROP_SIZE = 128
OVERLAP_CROP_SIZE = 512
MAX_TILES = 4096
SEASON_ORDER = ("winter", "spring", "summer", "autumn")
SCENE_IDS = tuple(SCENES_REGISTRY.keys())
METRIC_COLUMNS = (
    "judge1_status", "judge1_bias_db", "judge1_var_ln_r", "judge1_psi1_target",
    "judge1_d_rho", "judge2_rmse_pct", "judge2_mse_ln", "looks_est", "enl", "epi",
    "bias_db", "ssi", "smpi", "ratio_var", "moran_i", "psnr", "ssim",
)
BASE_FIELDS = ("run_id", "git_commit", "device", "scene_id", "season", "scope")
QY_FIELDS = BASE_FIELDS + (
    "win", "temporal_count_requested", "temporal_count_used", "selected_seasons",
    "judge2_reference_season", "elapsed_seconds",
) + METRIC_COLUMNS
MERLIN_FIELDS = BASE_FIELDS + (
    "patch_size_requested", "overlap_requested", "crop_px", "tile_count_per_channel",
    "run_status", "elapsed_seconds",
) + METRIC_COLUMNS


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


def _load_spring_data(scene_id: str):
    scene = SCENES_REGISTRY[scene_id]
    vv, vh, _, gt_vv, _ = load_scene_rasters(scene, temporal_key="spring")
    with np.load(scene.seasons_file) as season_data:
        available_seasons = [name for name in SEASON_ORDER if f"{name}_vv" in season_data and f"{name}_vh" in season_data]
        if "spring" not in available_seasons:
            raise ValueError(f"В сцене {scene_id} нет spring в сезонном стеке")
        season_names, reference_season = split_temporal_holdout(available_seasons, "spring")
        temporal_positions = [available_seasons.index(name) for name in season_names]
        stack_vv = [season_data[f"{name}_vv"].astype(np.float32) for name in season_names]
        stack_vh = [season_data[f"{name}_vh"].astype(np.float32) for name in season_names]
        ref2_vv = season_data[f"{reference_season}_vv"].astype(np.float32) if reference_season else None
    if "spring" not in season_names:
        raise ValueError(f"В сцене {scene_id} нет spring в сезонном стеке")
    if reference_season is not None and reference_season in season_names:
        raise AssertionError(f"Judge 2 reference {reference_season} также попала во вход QY для {scene_id}")
    if any(frame.shape != vv.shape for frame in stack_vv + stack_vh):
        raise ValueError(f"Сезонные кадры сцены {scene_id} не выровнены с spring")
    if ref2_vv is not None and ref2_vv.shape != vv.shape:
        raise ValueError(f"Judge 2 reference сцены {scene_id} не выровнена с spring")
    target_index = season_names.index("spring")
    return (
        scene, vv.astype(np.float32), vh.astype(np.float32), gt_vv, ref2_vv,
        season_names, np.stack(stack_vv), np.stack(stack_vh), target_index,
        reference_season, temporal_positions,
    )


def _crop_center(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape
    crop_h, crop_w = min(height, size), min(width, size)
    y0, x0 = (height - crop_h) // 2, (width - crop_w) // 2
    return image[y0:y0 + crop_h, x0:x0 + crop_w]


def _metric_values(raw: np.ndarray, filtered: np.ndarray, gt: np.ndarray, ref2: np.ndarray) -> Dict[str, Any]:
    result = compute_metrics(raw, filtered, gt_lin=gt, looks=4.4, ref2_lin=ref2)
    return {key: result.get(key) for key in METRIC_COLUMNS}


def _same_metric_values(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return all(left.get(key) == right.get(key) for key in METRIC_COLUMNS)


def _validate_merlin_source_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Проверяет полный sweep на каждой сцене и согласованную provenance каждой строки."""
    legacy_configs = {
        *(("small_crop_128px", patch, 0, SMALL_CROP_SIZE) for patch in MERLIN_SMALL_PATCHES),
        *(("full_scene", patch, int(patch * 0.125), 0) for patch in MERLIN_FULL_PATCHES),
        *(("overlap_crop_512px", 256, overlap, OVERLAP_CROP_SIZE) for overlap in MERLIN_OVERLAPS),
    }
    current_configs = legacy_configs | {
        ("micro_crop_32px", patch, 0, MICRO_CROP_SIZE) for patch in MERLIN_MICRO_PATCHES
    }
    rows_by_scene: Dict[str, List[Tuple[str, int, int, int]]] = defaultdict(list)
    for row in rows:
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
        observed_set = set(observed)
        if len(observed) != len(observed_set) or observed_set not in (legacy_configs, current_configs):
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
    result: Dict[str, Any] = {"provenance": provenance}
    if len(provenance) == 1:
        result.update(provenance[0])
    return result


def _summarize(rows: Sequence[Mapping[str, Any]], group_keys: Sequence[str]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        group_key = tuple(row.get(key) for key in group_keys)
        groups[group_key].append(row)

    output: List[Dict[str, Any]] = []
    summary_metrics = ("judge2_rmse_pct", "judge2_mse_ln", "judge1_bias_db", "judge1_d_rho", "enl", "epi", "ssi", "smpi", "ratio_var", "moran_i", "psnr", "ssim", "elapsed_seconds")
    for group_key, items in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        completed = [item for item in items if item.get("run_status", "OK") == "OK"]
        status_counts: Dict[str, int] = defaultdict(int)
        for item in items:
            status_counts[str(item.get("judge1_status") or item.get("run_status"))] += 1
        record = dict(zip(group_keys, group_key))
        record.update({
            "scene_count": len({item.get("scene_id") for item in completed}),
            "completed_runs": len(completed),
            "skipped_runs": len(items) - len(completed),
            "judge1_pass_count": sum(item.get("judge1_status") == "PASS" for item in completed),
            "judge1_pass_rate": (
                sum(item.get("judge1_status") == "PASS" for item in completed) / len(completed)
                if completed else None
            ),
            "judge1_status_counts": json.dumps(status_counts, ensure_ascii=False, sort_keys=True),
        })
        for metric in summary_metrics:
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
        record.update({"run_id": run_id, "git_commit": commit, "device": device_name, "scope": "full_scene"})
    fields = ("run_id", "git_commit", "device", "scope", "win", "temporal_count_requested", "temporal_count_used",
              "scene_count", "completed_runs", "skipped_runs", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts")
    fields += tuple(f"{metric}_{stat}" for metric in (
        "judge2_rmse_pct", "judge2_mse_ln", "judge1_bias_db", "judge1_d_rho", "enl", "epi", "ssi", "smpi",
        "ratio_var", "moran_i", "psnr", "ssim", "elapsed_seconds"
    ) for stat in ("mean", "median", "std"))
    _atomic_write_csv(os.path.join(output_dir, "quegan_yu_summary.csv"), groups, fields)


def _write_merlin_summary(output_dir: str, run_id: str, commit: str, device_name: str, rows: Sequence[Mapping[str, Any]]) -> None:
    groups = _summarize(rows, ("scope", "patch_size_requested", "overlap_requested", "crop_px"))
    for record in groups:
        record.update({"run_id": run_id, "git_commit": commit, "device": device_name})
    fields = ("run_id", "git_commit", "device", "scope", "patch_size_requested", "overlap_requested", "crop_px",
              "scene_count", "completed_runs", "skipped_runs", "judge1_pass_count", "judge1_pass_rate", "judge1_status_counts")
    fields += tuple(f"{metric}_{stat}" for metric in (
        "judge2_rmse_pct", "judge2_mse_ln", "judge1_bias_db", "judge1_d_rho", "enl", "epi", "ssi", "smpi",
        "ratio_var", "moran_i", "psnr", "ssim", "elapsed_seconds"
    ) for stat in ("mean", "median", "std"))
    _atomic_write_csv(os.path.join(output_dir, "merlin_summary.csv"), groups, fields)


def run_qy_ablation(output_dir: str, run_id: str, commit: str, device_name: str) -> List[Dict[str, Any]]:
    spec = FilterRegistry.get("quegan_yu")
    rows: List[Dict[str, Any]] = []
    output_path = os.path.join(output_dir, "quegan_yu_detail.csv")
    for scene_number, scene_id in enumerate(SCENE_IDS, 1):
        (scene, vv, vh, gt, ref2, season_names, stack_vv, stack_vh, target_index,
         reference_season, temporal_positions) = _load_spring_data(scene_id)
        for win in QY_WINDOWS:
            for requested_count in QY_TEMPORAL_COUNTS:
                used_indices = filters_proposed._select_temporal_indices(
                    len(season_names), target_index, requested_count, temporal_positions
                )
                started = time.perf_counter()
                out_vv, _ = spec.execute(
                    vv, vh, temporal_stack_vv=stack_vv, temporal_stack_vh=stack_vh,
                    temporal_target_index=target_index, temporal_positions=temporal_positions,
                    win=win, temporal_count=requested_count,
                )
                elapsed = time.perf_counter() - started
                row = {
                    "run_id": run_id, "git_commit": commit, "device": device_name,
                    "scene_id": scene_id, "season": "spring", "scope": "full_scene",
                    "win": win, "temporal_count_requested": requested_count,
                    "temporal_count_used": len(used_indices),
                    "selected_seasons": ";".join(season_names[idx] for idx in used_indices),
                    "judge2_reference_season": reference_season,
                    "elapsed_seconds": elapsed,
                    **_metric_values(vv, out_vv, gt, ref2),
                }
                rows.append(row)
        _atomic_write_csv(output_path, rows, QY_FIELDS)
        _write_qy_summary(output_dir, run_id, commit, device_name, rows)
        print(f"QY: сцена {scene_number}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)

        scene_rows = [row for row in rows if row["scene_id"] == scene_id]
        by_count: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
        for row in scene_rows:
            by_count[int(row["temporal_count_requested"])].append(row)
        one_date_rows = [row for row in scene_rows if row["temporal_count_requested"] == 1]
        if any(not _same_metric_values(one_date_rows[0], row) for row in one_date_rows[1:]):
            raise AssertionError(f"QY: окно win меняет результат при temporal_count=1 для {scene_id}")
        if not _same_metric_values(by_count[0][0], by_count[4][0]):
            raise AssertionError(f"QY: temporal_count=0 и temporal_count=4 должны совпадать для {scene_id}")
        for win in QY_WINDOWS:
            same_window = {
                count: next(row for row in scene_rows if row["win"] == win and row["temporal_count_requested"] == count)
                for count in (3, 4, 0)
            }
            if not (
                _same_metric_values(same_window[3], same_window[4])
                and _same_metric_values(same_window[4], same_window[0])
            ):
                raise AssertionError(
                    f"QY: temporal_count 3, 4 и 0 должны совпадать при win={win} после holdout-ссылки для {scene_id}"
                )
    return rows


def run_merlin_ablation(output_dir: str, run_id: str, commit: str, device_name: str) -> List[Dict[str, Any]]:
    spec = FilterRegistry.get("mer_extremedeep")
    rows: List[Dict[str, Any]] = []
    output_path = os.path.join(output_dir, "merlin_detail.csv")
    warm_image = np.linspace(0.1, 0.9, 64 * 64, dtype=np.float32).reshape(64, 64)
    spec.execute(warm_image, warm_image, patch_size=64, overlap=8, max_tiles=MAX_TILES)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for scene_number, scene_id in enumerate(SCENE_IDS, 1):
        _, vv, vh, gt, ref2, *_ = _load_spring_data(scene_id)
        configs: List[Tuple[str, int, int, int]] = []
        configs.extend(("micro_crop_32px", patch, 0, MICRO_CROP_SIZE) for patch in MERLIN_MICRO_PATCHES)
        configs.extend(("small_crop_128px", patch, 0, SMALL_CROP_SIZE) for patch in MERLIN_SMALL_PATCHES)
        configs.extend(("full_scene", patch, int(patch * 0.125), 0) for patch in MERLIN_FULL_PATCHES)
        configs.extend(("overlap_crop_512px", 256, overlap, OVERLAP_CROP_SIZE) for overlap in MERLIN_OVERLAPS)

        for scope, patch_size, overlap, crop_size in configs:
            input_vv = _crop_center(vv, crop_size) if crop_size else vv
            input_vh = _crop_center(vh, crop_size) if crop_size else vh
            input_gt = _crop_center(gt, crop_size) if crop_size and gt is not None else gt
            input_ref2 = _crop_center(ref2, crop_size) if crop_size and ref2 is not None else ref2
            tile_count = filters_suite.estimate_dl_tile_count(input_vv.shape, patch_size, overlap)
            row: Dict[str, Any] = {
                "run_id": run_id, "git_commit": commit, "device": device_name,
                "scene_id": scene_id, "season": "spring", "scope": scope,
                "patch_size_requested": patch_size, "overlap_requested": overlap,
                "crop_px": crop_size, "tile_count_per_channel": tile_count,
                "run_status": "OK", "elapsed_seconds": None,
            }
            if patch_size > 768:
                row["run_status"] = "SKIPPED_MEMORY_LIMIT"
                row.update({metric: None for metric in METRIC_COLUMNS})
                rows.append(row)
                continue
            if tile_count > MAX_TILES:
                row["run_status"] = "SKIPPED_TILE_LIMIT"
                row.update({metric: None for metric in METRIC_COLUMNS})
                rows.append(row)
                continue

            started = time.perf_counter()
            out_vv, _ = spec.execute(
                input_vv, input_vh, patch_size=patch_size, overlap=overlap, max_tiles=MAX_TILES
            )
            row["elapsed_seconds"] = time.perf_counter() - started
            row.update(_metric_values(input_vv, out_vv, input_gt, input_ref2))
            rows.append(row)

        _atomic_write_csv(output_path, rows, MERLIN_FIELDS)
        _write_merlin_summary(output_dir, run_id, commit, device_name, rows)
        print(f"MERLIN: сцена {scene_number}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)
    return rows


def run_merlin_micro_ablation(
    output_dir: str, run_id: str, commit: str, device_name: str,
    existing_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Добавляет минимальные patch_size=1..7 на одинаковом участке 32×32 каждой сцены."""
    spec = FilterRegistry.get("mer_extremedeep")
    rows: List[Dict[str, Any]] = [dict(row) for row in (existing_rows or ())]
    output_path = os.path.join(output_dir, "merlin_detail.csv")
    warm_image = np.linspace(0.1, 0.9, 32 * 32, dtype=np.float32).reshape(32, 32)
    spec.execute(warm_image, warm_image, patch_size=8, overlap=0, max_tiles=MAX_TILES)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    for scene_number, scene_id in enumerate(SCENE_IDS, 1):
        _, vv, vh, gt, ref2, *_ = _load_spring_data(scene_id)
        input_vv = _crop_center(vv, MICRO_CROP_SIZE)
        input_vh = _crop_center(vh, MICRO_CROP_SIZE)
        input_gt = _crop_center(gt, MICRO_CROP_SIZE) if gt is not None else None
        input_ref2 = _crop_center(ref2, MICRO_CROP_SIZE) if ref2 is not None else None
        for patch_size in MERLIN_MICRO_PATCHES:
            overlap = 0
            tile_count = filters_suite.estimate_dl_tile_count(input_vv.shape, patch_size, overlap)
            row: Dict[str, Any] = {
                "run_id": run_id, "git_commit": commit, "device": device_name,
                "scene_id": scene_id, "season": "spring", "scope": "micro_crop_32px",
                "patch_size_requested": patch_size, "overlap_requested": overlap,
                "crop_px": MICRO_CROP_SIZE, "tile_count_per_channel": tile_count,
                "run_status": "OK", "elapsed_seconds": None,
            }
            if tile_count > MAX_TILES:
                row["run_status"] = "SKIPPED_TILE_LIMIT"
                row.update({metric: None for metric in METRIC_COLUMNS})
            else:
                started = time.perf_counter()
                out_vv, _ = spec.execute(
                    input_vv, input_vh, patch_size=patch_size, overlap=overlap, max_tiles=MAX_TILES
                )
                row["elapsed_seconds"] = time.perf_counter() - started
                row.update(_metric_values(input_vv, out_vv, input_gt, input_ref2))
            rows.append(row)
        _atomic_write_csv(output_path, rows, MERLIN_FIELDS)
        _write_merlin_summary(output_dir, run_id, commit, device_name, rows)
        print(f"MERLIN micro: сцена {scene_number}/{len(SCENE_IDS)} {scene_id}; строк={len(rows)}", flush=True)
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
    manifest = {
        "run_id": run_id,
        "status": "running",
        "git_commit": commit,
        "device": device_name,
        "output_dir": os.path.relpath(output_dir, PROJECT_DIR),
        "judge2_reference_policy": "next_available_season_excluded_from_temporal_filter_input",
        "q_y_settings": {"windows": list(QY_WINDOWS), "temporal_counts": list(QY_TEMPORAL_COUNTS)},
        "merlin_settings": {
            "micro_crop_patches": list(MERLIN_MICRO_PATCHES),
            "small_crop_patches": list(MERLIN_SMALL_PATCHES),
            "full_scene_patches": list(MERLIN_FULL_PATCHES),
            "overlap_patch_size": 256,
            "overlaps": list(MERLIN_OVERLAPS),
            "micro_crop_px": MICRO_CROP_SIZE,
            "small_crop_px": SMALL_CROP_SIZE,
            "overlap_crop_px": OVERLAP_CROP_SIZE,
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
        merlin_source = os.environ.get("SAR_ABLATION_MERLIN_SOURCE", "").strip()
        if merlin_source:
            source_dir = os.path.abspath(merlin_source)
            required_files = ("merlin_detail.csv", "merlin_summary.csv")
            for filename in required_files:
                source_path = os.path.join(source_dir, filename)
                if not os.path.isfile(source_path):
                    raise FileNotFoundError(f"Нет готового MERLIN CSV для переноса: {source_path}")
                shutil.copy2(source_path, os.path.join(output_dir, filename))
            manifest["merlin_source_dir"] = os.path.relpath(source_dir, PROJECT_DIR)
            with open(os.path.join(output_dir, "merlin_detail.csv"), encoding="utf-8-sig", newline="") as handle:
                source_rows = list(csv.DictReader(handle))
            source_metadata = _validate_merlin_source_rows(source_rows)
            manifest["merlin_source_provenance"] = source_metadata["provenance"]
            print(f"Перенесены исходные MERLIN CSV: {source_dir}", flush=True)
            if not any(row.get("scope") == "micro_crop_32px" for row in source_rows):
                merlin_rows = run_merlin_micro_ablation(output_dir, run_id, commit, device_name, source_rows)
                manifest["merlin_micro_rows"] = len(merlin_rows) - len(source_rows)
            else:
                merlin_rows = source_rows
            manifest["merlin_rows"] = len(merlin_rows)
        else:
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
