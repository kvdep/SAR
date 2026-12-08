# -*- coding: utf-8 -*-
"""Объединяет лучшие конфигурации и метрики из всех проведённых абляций (QY, MERLIN,
10 выделяющихся методов, 29 остальных методов + raw) в единую сводку для 42 фильтров.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)
PROJECT_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from filter_registry import FilterRegistry
import filters_proposed
import filters_suite
from run_extra_methods_ablation import _params_str
from run_filter_ablation import _atomic_write_csv, _atomic_write_json


CONSOLIDATED_FIELDS = (
    "filter_id", "filter_name", "category", "source_ablation",
    "default_kwargs_json", "default_status", "default_rmse_pct", "default_mse_ln",
    "default_enl", "default_epi", "default_d_rho", "default_bias_db",
    "best_kwargs_json", "best_status", "best_pass_count", "best_rmse_pct",
    "best_mse_ln", "best_enl", "best_epi", "best_d_rho", "best_bias_db",
    "delta_rmse_pct", "delta_enl", "improvement_note",
)


def _modal_status(status_counts_json: str) -> str:
    counts = json.loads(status_counts_json)
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _pick_qy_best(qy_summary_path: str, reg_defaults: Mapping[str, Any]) -> Dict[str, Any]:
    with open(qy_summary_path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("season") == "spring"]

    def _kw(r: Mapping[str, Any]) -> Dict[str, Any]:
        return {"win": int(r["win"]), "temporal_count": int(r["temporal_count_requested"])}

    default_row = next(
        r for r in rows
        if int(r["win"]) == int(reg_defaults.get("win", 7))
        and int(r["temporal_count_requested"]) == int(reg_defaults.get("temporal_count", 0))
    )
    candidates = [r for r in rows if int(r["win"]) > 1 and int(r["temporal_count_used"]) > 1]

    def sort_key(r: Mapping[str, Any]) -> Tuple[int, int, float]:
        pass_cnt = int(r["judge1_pass_count"])
        return (0 if pass_cnt > 0 else 1, -pass_cnt, float(r["judge2_rmse_pct_mean"]))

    best = min(candidates, key=sort_key)
    def_rmse, best_rmse = float(default_row["judge2_rmse_pct_mean"]), float(best["judge2_rmse_pct_mean"])
    def_enl, best_enl = float(default_row["enl_mean"]), float(best["enl_mean"])
    return {
        "filter_id": "quegan_yu",
        "source_ablation": "ablation_qy",
        "default_kwargs_json": _params_str(_kw(default_row)),
        "default_status": _modal_status(default_row["judge1_status_counts"]),
        "default_rmse_pct": def_rmse,
        "default_mse_ln": float(default_row["judge2_mse_ln_mean"]),
        "default_enl": def_enl,
        "default_epi": float(default_row["epi_mean"]),
        "default_d_rho": float(default_row["judge1_d_rho_mean"]),
        "default_bias_db": float(default_row["judge1_bias_db_mean"]),
        "best_kwargs_json": _params_str(_kw(best)),
        "best_status": _modal_status(best["judge1_status_counts"]),
        "best_pass_count": int(best["judge1_pass_count"]),
        "best_rmse_pct": best_rmse,
        "best_mse_ln": float(best["judge2_mse_ln_mean"]),
        "best_enl": best_enl,
        "best_epi": float(best["epi_mean"]),
        "best_d_rho": float(best["judge1_d_rho_mean"]),
        "best_bias_db": float(best["judge1_bias_db_mean"]),
        "delta_rmse_pct": best_rmse - def_rmse,
        "delta_enl": best_enl - def_enl,
        "improvement_note": (
            f"PASS {default_row['judge1_pass_count']}->{best['judge1_pass_count']}/8; "
            f"RMSE {best_rmse - def_rmse:+.2f}%"
        ),
    }


def _pick_merlin_best(merlin_summary_path: str, reg_defaults: Mapping[str, Any]) -> Dict[str, Any]:
    with open(merlin_summary_path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if int(r["crop_px"]) == 0]

    def _kw(r: Mapping[str, Any]) -> Dict[str, Any]:
        return {"patch_size": int(r["patch_size_requested"]), "overlap": int(r["overlap_requested"])}

    default_row = next(
        r for r in rows
        if int(r["patch_size_requested"]) == int(reg_defaults.get("patch_size", 256))
        and int(r["overlap_requested"]) == int(reg_defaults.get("overlap", 32))
    )

    def sort_key(r: Mapping[str, Any]) -> Tuple[int, int, float, float]:
        pass_cnt = int(r["judge1_pass_count"])
        return (0 if pass_cnt > 0 else 1, -pass_cnt, float(r["judge2_rmse_pct_mean"]), float(r["elapsed_seconds_mean"]))

    best = min(rows, key=sort_key)
    def_rmse, best_rmse = float(default_row["judge2_rmse_pct_mean"]), float(best["judge2_rmse_pct_mean"])
    def_enl, best_enl = float(default_row["enl_mean"]), float(best["enl_mean"])
    return {
        "filter_id": "mer_extremedeep",
        "source_ablation": "ablation_merlin",
        "default_kwargs_json": _params_str(_kw(default_row)),
        "default_status": _modal_status(default_row["judge1_status_counts"]),
        "default_rmse_pct": def_rmse,
        "default_mse_ln": float(default_row["judge2_mse_ln_mean"]),
        "default_enl": def_enl,
        "default_epi": float(default_row["epi_mean"]),
        "default_d_rho": float(default_row["judge1_d_rho_mean"]),
        "default_bias_db": float(default_row["judge1_bias_db_mean"]),
        "best_kwargs_json": _params_str(_kw(best)),
        "best_status": _modal_status(best["judge1_status_counts"]),
        "best_pass_count": int(best["judge1_pass_count"]),
        "best_rmse_pct": best_rmse,
        "best_mse_ln": float(best["judge2_mse_ln_mean"]),
        "best_enl": best_enl,
        "best_epi": float(best["epi_mean"]),
        "best_d_rho": float(best["judge1_d_rho_mean"]),
        "best_bias_db": float(best["judge1_bias_db_mean"]),
        "delta_rmse_pct": best_rmse - def_rmse,
        "delta_enl": best_enl - def_enl,
        "improvement_note": f"RMSE {best_rmse - def_rmse:+.2f}%; ENL {best_enl - def_enl:+.2f}",
    }


def _load_best_csv(best_csv_path: str, source_tag: str, registry: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with open(best_csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            fid = r["filter_id"]
            out[fid] = {
                "filter_id": fid,
                "source_ablation": source_tag,
                "default_kwargs_json": _params_str(registry[fid].default_kwargs),
                "default_status": r["default_status"],
                "default_rmse_pct": float(r["default_rmse_pct"]),
                "default_mse_ln": float(r["default_mse_ln"]),
                "default_enl": float(r["default_enl"]),
                "default_epi": float(r["default_epi"]),
                "default_d_rho": float(r["default_d_rho"]),
                "default_bias_db": float(r["default_bias_db"]),
                "best_kwargs_json": r["best_params_json"],
                "best_status": r["best_status"],
                "best_pass_count": int(r["best_pass_count"]),
                "best_rmse_pct": float(r["best_rmse_pct"]),
                "best_mse_ln": float(r["best_mse_ln"]),
                "best_enl": float(r["best_enl"]),
                "best_epi": float(r["best_epi"]),
                "best_d_rho": float(r["best_d_rho"]),
                "best_bias_db": float(r["best_bias_db"]),
                "delta_rmse_pct": float(r["delta_rmse_pct"]),
                "delta_enl": float(r["delta_enl"]),
                "improvement_note": r["improvement_note"],
            }
    return out


def main() -> None:
    ablation_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    with open(os.path.join(ablation_root, "latest_run.json"), encoding="utf-8") as f:
        qy_mer_manifest = json.load(f)
    with open(os.path.join(ablation_root, "latest_extra_run.json"), encoding="utf-8") as f:
        extra_manifest = json.load(f)
    with open(os.path.join(ablation_root, "latest_remaining_run.json"), encoding="utf-8") as f:
        rem_manifest = json.load(f)
    lit_manifest_path = os.path.join(ablation_root, "latest_lit315_run.json")
    lit_manifest = json.load(open(lit_manifest_path, encoding="utf-8")) if os.path.isfile(lit_manifest_path) else None

    for tag, m in (("latest_run", qy_mer_manifest), ("latest_extra_run", extra_manifest), ("latest_remaining_run", rem_manifest)):
        if m.get("status") != "complete":
            raise RuntimeError(f"{tag} имеет статус {m.get('status')} вместо complete")
    if lit_manifest is not None and lit_manifest.get("status") != "complete":
        raise RuntimeError(f"latest_lit315_run имеет статус {lit_manifest.get('status')} вместо complete")

    with open(os.path.join(PROJECT_DIR, "overall_average_eval_results.json"), encoding="utf-8") as f:
        overall = json.load(f)

    registry = FilterRegistry.list_all()
    records: Dict[str, Dict[str, Any]] = {}
    records["quegan_yu"] = _pick_qy_best(
        os.path.join(PROJECT_DIR, qy_mer_manifest["output_dir"], "quegan_yu_summary.csv"),
        registry["quegan_yu"].default_kwargs,
    )
    records["mer_extremedeep"] = _pick_merlin_best(
        os.path.join(PROJECT_DIR, qy_mer_manifest["output_dir"], "merlin_summary.csv"),
        registry["mer_extremedeep"].default_kwargs,
    )
    records.update(_load_best_csv(
        os.path.join(PROJECT_DIR, extra_manifest["output_dir"], "extra_methods_best.csv"),
        "ablation_extra_10",
        registry,
    ))
    records.update(_load_best_csv(
        os.path.join(PROJECT_DIR, rem_manifest["output_dir"], "remaining_methods_best.csv"),
        "ablation_remaining_29",
        registry,
    ))
    if lit_manifest is not None:
        records.update(_load_best_csv(
            os.path.join(PROJECT_DIR, lit_manifest["output_dir"], "lit315_methods_best.csv"),
            "ablation_lit315_7",
            registry,
        ))

    raw_ov = overall["raw"]
    records["raw"] = {
        "filter_id": "raw",
        "source_ablation": "baseline_raw",
        "default_kwargs_json": "{}",
        "default_status": raw_ov["judge1_status"],
        "default_rmse_pct": float(raw_ov["judge2_rmse_pct"]),
        "default_mse_ln": float(raw_ov["judge2_mse_ln"]),
        "default_enl": float(raw_ov["enl"]),
        "default_epi": float(raw_ov["epi"]),
        "default_d_rho": float(raw_ov["judge1_d_rho"]),
        "default_bias_db": float(raw_ov["judge1_bias_db"]),
        "best_kwargs_json": "{}",
        "best_status": raw_ov["judge1_status"],
        "best_pass_count": 0,
        "best_rmse_pct": float(raw_ov["judge2_rmse_pct"]),
        "best_mse_ln": float(raw_ov["judge2_mse_ln"]),
        "best_enl": float(raw_ov["enl"]),
        "best_epi": float(raw_ov["epi"]),
        "best_d_rho": float(raw_ov["judge1_d_rho"]),
        "best_bias_db": float(raw_ov["judge1_bias_db"]),
        "delta_rmse_pct": 0.0,
        "delta_enl": 0.0,
        "improvement_note": "Исходный сигнал без параметров",
    }

    missing = set(registry.keys()) - set(records.keys())
    if missing:
        raise RuntimeError(f"Отсутствуют методы в сводке: {sorted(missing)}")

    final_rows: List[Dict[str, Any]] = []
    for fid, spec in registry.items():
        rec = dict(records[fid])
        rec["filter_name"] = spec.name
        rec["category"] = spec.category
        final_rows.append(rec)

    final_rows.sort(key=lambda r: (
        0 if r["best_pass_count"] > 0 else 1,
        -int(r["best_pass_count"]),
        0 if r["best_status"] != "RATIO_EXPLODE" else 1,
        float(r["best_rmse_pct"]),
        r["filter_id"],
    ))

    out_csv = os.path.join(ablation_root, "all_42_methods_best.csv")
    out_json = os.path.join(ablation_root, "all_42_methods_best.json")
    _atomic_write_csv(out_csv, final_rows, CONSOLIDATED_FIELDS)
    _atomic_write_json(out_json, {"count": len(final_rows), "methods": final_rows})
    print(f"Сводная таблица всех {len(final_rows)} подходов сохранена: {out_csv}", flush=True)


if __name__ == "__main__":
    main()
