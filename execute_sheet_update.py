# -*- coding: utf-8 -*-
"""Экспортирует результаты SAR в CSV и синхронизирует их с Google Sheets API."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from benchmark_sorting import export_benchmark_csv, prepare_benchmark_rows
from google_sheets_sync import load_csv_rows, sync_google_sheets


SCENE_TITLES = {
    "benevento": "Холмы и агроландшафт — Беневенто",
    "rome": "Плотная застройка — Рим",
    "serre_poncon": "Водохранилище и Альпы — Сер-Понсон",
    "forest": "Бореальный лес — Тверская область",
    "city": "Мегаполис и река — Москва СЗАО",
    "water": "Морская акватория — Черное море",
    "desert": "Полупустыня — Астраханская область",
    "mountain": "Высокогорный рельеф — Эльбрус",
}
LEGACY_GT_SHEET_TITLES = (
    "Холмы и агроландшафт — Беневенто (GT)",
    "Плотная застройка — Рим (GT)",
    "Водохранилище и Альпы — Сер-Понсон (GT)",
)


def prepare_rows(results_dict: Dict[str, Dict[str, Any]], ranking_key: str = "judge2_mse_ln"):
    """Использует общий порядок столбцов и строк для всех benchmark-экспортов."""
    return prepare_benchmark_rows(results_dict)


def main() -> None:
    """Создаёт CSV из рассчитанных JSON и передаёт перечитанные значения в Sheets."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "HTML Визуализация", "результаты_фильтрации")
    csv_dir = os.path.join(results_dir, "sheets_csv")

    with open(os.path.join(base_dir, "overall_average_eval_results.json"), "r", encoding="utf-8") as handle:
        overall_data = json.load(handle)
    with open(os.path.join(base_dir, "all_scenes_eval_results.json"), "r", encoding="utf-8") as handle:
        all_scenes_data = json.load(handle)

    tables = {}
    export_specs = [("Сводный бенчмарк (8 полигонов)", "benchmark_overall.csv", overall_data)]
    export_specs.extend(
        (title, f"benchmark_{scene_id}.csv", all_scenes_data[scene_id])
        for scene_id, title in SCENE_TITLES.items()
        if scene_id in all_scenes_data
    )
    for title, filename, data in export_specs:
        csv_path = os.path.join(csv_dir, filename)
        export_benchmark_csv(data, csv_path)
        tables[title] = load_csv_rows(csv_path)
        print(f"CSV создан и перечитан: {csv_path}")

    from metrics_methodology import get_methodology_rows
    tables["Методика расчета метрик"] = get_methodology_rows()

    ablation_root = os.path.join(results_dir, "ablation")
    manifest_path = os.path.join(ablation_root, "latest_run.json")
    ablation_specs = (
        ("Абляция QY — сводка", "quegan_yu_summary.csv"),
        ("Абляция QY — детали", "quegan_yu_detail.csv"),
        ("Абляция MERLIN — сводка", "merlin_summary.csv"),
        ("Абляция MERLIN — детали", "merlin_detail.csv"),
    )
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("status") == "complete":
            ablation_dir = os.path.join(base_dir, manifest["output_dir"])
            for title, filename in ablation_specs:
                csv_path = os.path.join(ablation_dir, filename)
                if os.path.isfile(csv_path):
                    tables[title] = load_csv_rows(csv_path)
                    print(f"CSV абляции создан и перечитан: {csv_path}")
        else:
            print(f"Абляция имеет статус {manifest.get('status')}; её CSV не отправляются в Sheets.")

    extra_manifest_path = os.path.join(ablation_root, "latest_extra_run.json")
    extra_specs = (
        ("Абляция 10 методов — лучшие", "extra_methods_best.csv"),
        ("Абляция 10 методов — сводка", "extra_methods_summary.csv"),
        ("Абляция 10 методов — детали", "extra_methods_detail.csv"),
    )
    if os.path.isfile(extra_manifest_path):
        with open(extra_manifest_path, "r", encoding="utf-8") as handle:
            extra_manifest = json.load(handle)
        if extra_manifest.get("status") == "complete":
            extra_dir = os.path.join(base_dir, extra_manifest["output_dir"])
            for title, filename in extra_specs:
                csv_path = os.path.join(extra_dir, filename)
                if os.path.isfile(csv_path):
                    tables[title] = load_csv_rows(csv_path)
                    print(f"CSV доп. абляции прочитан: {csv_path}")

    rem_manifest_path = os.path.join(ablation_root, "latest_remaining_run.json")
    rem_specs = (
        ("Абляция 29 методов — лучшие", "remaining_methods_best.csv"),
        ("Абляция 29 методов — сводка", "remaining_methods_summary.csv"),
        ("Абляция 29 методов — детали", "remaining_methods_detail.csv"),
    )
    if os.path.isfile(rem_manifest_path):
        with open(rem_manifest_path, "r", encoding="utf-8") as handle:
            rem_manifest = json.load(handle)
        if rem_manifest.get("status") == "complete":
            rem_dir = os.path.join(base_dir, rem_manifest["output_dir"])
            for title, filename in rem_specs:
                csv_path = os.path.join(rem_dir, filename)
                if os.path.isfile(csv_path):
                    tables[title] = load_csv_rows(csv_path)
                    print(f"CSV прочих абляций прочитан: {csv_path}")

    lit_manifest_path = os.path.join(ablation_root, "latest_lit315_run.json")
    lit_specs = (
        ("Абляция 7 новых (315) — лучшие", "lit315_methods_best.csv"),
        ("Абляция 7 новых (315) — сводка", "lit315_methods_summary.csv"),
        ("Абляция 7 новых (315) — детали", "lit315_methods_detail.csv"),
    )
    if os.path.isfile(lit_manifest_path):
        with open(lit_manifest_path, "r", encoding="utf-8") as handle:
            lit_manifest = json.load(handle)
        if lit_manifest.get("status") == "complete":
            lit_dir = os.path.join(base_dir, lit_manifest["output_dir"])
            for title, filename in lit_specs:
                csv_path = os.path.join(lit_dir, filename)
                if os.path.isfile(csv_path):
                    tables[title] = load_csv_rows(csv_path)
                    print(f"CSV абляции 315 прочитан: {csv_path}")

    all_best_csv = os.path.join(ablation_root, "all_42_methods_best.csv")
    remove_titles = list(LEGACY_GT_SHEET_TITLES)
    if os.path.isfile(all_best_csv):
        rows_best = load_csv_rows(all_best_csv)
        n_methods = max(len(rows_best) - 1, 42)
        sheet_title = f"Лучшие по всем {n_methods} методам"
        tables[sheet_title] = rows_best
        if sheet_title != "Лучшие по всем 42 методам":
            remove_titles.append("Лучшие по всем 42 методам")
        print(f"Сводный CSV лучших ({max(len(rows_best) - 1, 0)}) прочитан: {all_best_csv}")

    seasonal_res_dir = os.path.join(base_dir, "Сезонные_окна_RABASAR", "results")
    for title, fname in (
        ("Сезоны RABASAR — холодный старт", "season_coldstart_metrics.csv"),
        ("Сезоны RABASAR — инвариантность", "season_speckle_invariance.csv"),
        ("Сезоны RABASAR — покрытие в году", "season_annual_uptime_days.csv"),
    ):
        csv_p = os.path.join(seasonal_res_dir, fname)
        if os.path.isfile(csv_p):
            tables[title] = load_csv_rows(csv_p)
            print(f"Сезонный CSV прочитан: {csv_p}")

    verified = sync_google_sheets(tables, remove_titles=remove_titles)
    print(f"Готово: Google Sheets подтвердили чтением {len(verified)} листов.")


if __name__ == "__main__":
    main()
