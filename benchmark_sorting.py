# -*- coding: utf-8 -*-
"""Единый порядок и CSV-представление строк benchmark-таблиц."""

from __future__ import annotations

import csv
import math
import os
from typing import Any, List, Mapping, Tuple


BENCHMARK_HEADERS = [
    "Название метода",
    "Вердикт Судьи 1",
    "Судья 2: RMSE (%)",
    "Судья 2: MSE_ln",
    "Скорость (с)",
    "Судья 1: Скор [0..1]",
    "Судья 1: Bias (дБ)",
    "Судья 1: Var(ln r)",
    "Судья 1: Цель psi1(L)",
    "Судья 1: Цель rho_s",
    "Судья 1: d_rho",
    "Оценка взглядов L",
    "ENL",
    "EPI",
    "Bias (дБ)",
    "SSI",
    "SMPI",
    "Var(r)",
    "Moran's I",
    "VH: Скор Судьи 1",
    "VH: Bias (дБ)",
    "VH: Судья 2 RMSE (%)",
    "PSNR (дБ)",
    "SSIM",
]

_SORT_METRICS = (
    "judge2_rmse_pct",
    "judge2_mse_ln",
    "speed_sec",
    "judge1_score",
    "judge1_bias_db",
    "judge1_var_ln_r",
    "judge1_psi1_target",
    "judge1_rho_s_target",
    "judge1_d_rho",
    "looks_est",
    "enl",
    "epi",
    "bias_db",
    "ssi",
    "smpi",
    "ratio_var",
    "moran_i",
    "vh_judge1_score",
    "vh_bias_db",
    "vh_judge2_rmse_pct",
    "psnr",
    "ssim",
)

_ROW_METRICS = _SORT_METRICS

# Метрики, где больше = лучше (сортировка по убыванию)
_DESCENDING_METRICS = {"judge1_score", "vh_judge1_score", "enl", "epi", "psnr", "ssim"}

# Знаковые метрики с целью 0.0 (сортировка по |val|, чтобы -26 дБ не считалось лучше 0.0 дБ)
_ABS_ZERO_TARGET_METRICS = {"judge1_bias_db", "bias_db", "vh_bias_db", "judge1_d_rho"}

# Иерархия групп вердиктов: PASS (0) < MIXED (1) < прочие не-аварийные (2) < критические аварии (3)
_VERDICT_TIERS = {
    "PASS": 0,
    "MIXED": 1,
    "UNDER_SMOOTH": 2,
    "OVER_SMOOTH": 2,
    "IDENTITY_DEGEN": 2,
    "BIAS_FAIL": 2,
    "RATIO_EXPLODE": 3,
    "NAN_OUTPUT": 3,
}


def _sort_number(metrics: Mapping[str, Any], key: str) -> float:
    value = metrics.get(key)
    try:
        value = float(value)
    except (TypeError, ValueError):
        return math.inf
    return value if math.isfinite(value) else math.inf


def _metric_sort_component(metrics: Mapping[str, Any], key: str) -> float:
    val = _sort_number(metrics, key)
    if not math.isfinite(val):
        return math.inf
    if key in _DESCENDING_METRICS:
        return -val
    if key in _ABS_ZERO_TARGET_METRICS:
        return abs(val)
    return val


def sort_benchmark_items(results: Mapping[str, Mapping[str, Any]]) -> List[Tuple[str, Mapping[str, Any]]]:
    """Сортирует методы: группа вердикта (PASS < MIXED < прочие < аварии), затем RMSE, MSE_ln, скорость, скор Судьи 1 и остальные метрики."""
    def key(item: Tuple[str, Mapping[str, Any]]) -> Tuple[Any, ...]:
        filter_id, metrics = item
        status = str(metrics.get("judge1_status") or "N/A")
        verdict_group = _VERDICT_TIERS.get(status, 2)
        metric_tuple = tuple(_metric_sort_component(metrics, m) for m in _SORT_METRICS)
        return (verdict_group, *metric_tuple, status, filter_id)

    return sorted(results.items(), key=key)


def prepare_benchmark_rows(results: Mapping[str, Mapping[str, Any]]) -> List[List[Any]]:
    """Формирует строки без дополнительного округления и подстановки нулей."""
    rows: List[List[Any]] = [BENCHMARK_HEADERS.copy()]
    for filter_id, metrics in sort_benchmark_items(results):
        row: List[Any] = [
            metrics.get("name") or filter_id,
            str(metrics.get("judge1_status") or "N/A"),
        ]
        for key in _ROW_METRICS:
            value = _sort_number(metrics, key)
            row.append(value if math.isfinite(value) else "")
        rows.append(row)
    return rows


def export_benchmark_csv(results: Mapping[str, Mapping[str, Any]], path: str) -> List[List[str]]:
    """Сохраняет строки и читает их обратно; возвращённые CSV-ячейки идут в Sheets."""
    rows = prepare_benchmark_rows(results)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))
