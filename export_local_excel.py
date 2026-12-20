# -*- coding: utf-8 -*-
"""Экспорт локальной копии таблицы оценки методов SAR в формате Excel (.xlsx).

Полностью соответствует структуре Google Таблицы (execute_sheet_update.py):
- сводный лист по 8 одноорбитным полигонам Sentinel-1 RTC;
- 8 листов сцен (без синтетического суффикса GT);
- лист "Методика расчета метрик" с актуальными формулами Судей 1 и 2;
- сводки абляций и сезонных окон;
- красные шапки #CC0000 (единый эталонный стиль), закрепление первой строки.
"""

import json
import os
import sys

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from benchmark_sorting import prepare_benchmark_rows
from google_sheets_sync import _number_format_for_header, load_csv_rows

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


def prepare_rows(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
    """Использует канонический порядок и сохраняет исходную точность метрик."""
    return prepare_benchmark_rows(results_dict)


HEADER_FILL = PatternFill(start_color="CC0000", end_color="CC0000", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")


def _unique_sheet_title(wb: openpyxl.Workbook, raw_title: str) -> str:
    """Возвращает уникальное имя листа Excel длиной <= 31 символ."""
    base = str(raw_title)[:31]
    if base not in wb.sheetnames:
        return base
    for idx in range(2, 100):
        suffix = f"_{idx}"
        cand = base[: 31 - len(suffix)] + suffix
        if cand not in wb.sheetnames:
            return cand
    return base


def populate_sheet(ws, rows, wrap_first_row=True):
    data_font = Font(name="Calibri", size=9)
    name_font = Font(name="Calibri", size=9, bold=True)
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_wrap = Alignment(horizontal="center", vertical="center", wrap_text=True)

    headers = rows[0] if rows else []
    col_formats = {}
    for idx, h in enumerate(headers, 1):
        spec = _number_format_for_header(h)
        if spec is not None:
            col_formats[idx] = spec[1]

    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            if r_idx == 1:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = align_wrap if wrap_first_row else align_center
            else:
                cell.font = name_font if c_idx == 1 else data_font
                cell.alignment = align_left if c_idx == 1 else align_center
                if isinstance(val, (int, float)) and c_idx in col_formats:
                    cell.number_format = col_formats[c_idx]

    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 48)


def populate_methodology(ws, rows):
    """Лист методики: 4 колонки, красная шапка, перенос текста, верхнее выравнивание."""
    align_top_wrap = Alignment(horizontal="left", vertical="top", wrap_text=True)
    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            if r_idx == 1:
                cell.fill = HEADER_FILL
                cell.font = HEADER_FONT
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            else:
                cell.font = Font(name="Calibri", size=9)
                cell.alignment = align_top_wrap

    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 26
    for letter in ("B", "C", "D"):
        ws.column_dimensions[letter].width = 52


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    with open(os.path.join(base_dir, "overall_average_eval_results.json"), "r", encoding="utf-8") as f:
        overall_data = json.load(f)
    with open(os.path.join(base_dir, "all_scenes_eval_results.json"), "r", encoding="utf-8") as f:
        all_scenes_data = json.load(f)

    # 1. Сводный лист
    ws_main = wb.create_sheet(_unique_sheet_title(wb, "Сводный бенчмарк (8 полигонов)"))
    populate_sheet(ws_main, prepare_rows(overall_data, "judge2_mse_ln"))

    # 2. Листы по сценам (8 одноорбитных полигонов)
    for sc_id, sc_title in SCENE_TITLES.items():
        if sc_id in all_scenes_data:
            ws_sc = wb.create_sheet(_unique_sheet_title(wb, sc_title))
            populate_sheet(ws_sc, prepare_rows(all_scenes_data[sc_id], "judge2_mse_ln"))

    # 3. Лист методики
    from metrics_methodology import get_methodology_rows

    ws_meth = wb.create_sheet(_unique_sheet_title(wb, "Методика расчета метрик"))
    populate_methodology(ws_meth, get_methodology_rows())

    # 4. Листы абляции (синхронно с Google Таблицей)
    ablation_root = os.path.join(base_dir, "HTML Визуализация", "результаты_фильтрации", "ablation")
    manifest_path = os.path.join(ablation_root, "latest_run.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        if manifest.get("status") == "complete":
            ab_dir = os.path.join(base_dir, manifest["output_dir"])
            for title, fname in (
                ("Абляция QY — сводка", "quegan_yu_summary.csv"),
                ("Абляция QY — детали", "quegan_yu_detail.csv"),
                ("Абляция MERLIN — сводка", "merlin_summary.csv"),
                ("Абляция MERLIN — детали", "merlin_detail.csv"),
            ):
                csv_p = os.path.join(ab_dir, fname)
                if os.path.isfile(csv_p):
                    ws_ab = wb.create_sheet(_unique_sheet_title(wb, title))
                    populate_sheet(ws_ab, load_csv_rows(csv_p))

    extra_manifest_path = os.path.join(ablation_root, "latest_extra_run.json")
    if os.path.isfile(extra_manifest_path):
        with open(extra_manifest_path, "r", encoding="utf-8") as mf:
            extra_manifest = json.load(mf)
        if extra_manifest.get("status") == "complete":
            extra_dir = os.path.join(base_dir, extra_manifest["output_dir"])
            for title, fname in (
                ("Абляция 10 методов — лучшие", "extra_methods_best.csv"),
                ("Абляция 10 методов — сводка", "extra_methods_summary.csv"),
                ("Абляция 10 методов — детали", "extra_methods_detail.csv"),
            ):
                csv_p = os.path.join(extra_dir, fname)
                if os.path.isfile(csv_p):
                    ws_ab = wb.create_sheet(_unique_sheet_title(wb, title))
                    populate_sheet(ws_ab, load_csv_rows(csv_p))

    rem_manifest_path = os.path.join(ablation_root, "latest_remaining_run.json")
    if os.path.isfile(rem_manifest_path):
        with open(rem_manifest_path, "r", encoding="utf-8") as mf:
            rem_manifest = json.load(mf)
        if rem_manifest.get("status") == "complete":
            rem_dir = os.path.join(base_dir, rem_manifest["output_dir"])
            for title, fname in (
                ("Абляция 29 методов — лучшие", "remaining_methods_best.csv"),
                ("Абляция 29 методов — сводка", "remaining_methods_summary.csv"),
                ("Абляция 29 методов — детали", "remaining_methods_detail.csv"),
            ):
                csv_p = os.path.join(rem_dir, fname)
                if os.path.isfile(csv_p):
                    ws_ab = wb.create_sheet(_unique_sheet_title(wb, title))
                    populate_sheet(ws_ab, load_csv_rows(csv_p))

    lit_manifest_path = os.path.join(ablation_root, "latest_lit315_run.json")
    if os.path.isfile(lit_manifest_path):
        with open(lit_manifest_path, "r", encoding="utf-8") as mf:
            lit_manifest = json.load(mf)
        if lit_manifest.get("status") == "complete":
            lit_dir = os.path.join(base_dir, lit_manifest["output_dir"])
            for title, fname in (
                ("Абляция 7 (315) — лучшие", "lit315_methods_best.csv"),
                ("Абляция 7 (315) — сводка", "lit315_methods_summary.csv"),
                ("Абляция 7 (315) — детали", "lit315_methods_detail.csv"),
            ):
                csv_p = os.path.join(lit_dir, fname)
                if os.path.isfile(csv_p):
                    ws_ab = wb.create_sheet(_unique_sheet_title(wb, title))
                    populate_sheet(ws_ab, load_csv_rows(csv_p))

    all_best_csv = os.path.join(ablation_root, "all_42_methods_best.csv")
    if os.path.isfile(all_best_csv):
        best_rows_excel = load_csv_rows(all_best_csv)
        ws_best = wb.create_sheet(_unique_sheet_title(wb, f"Лучшие по всем {max(len(best_rows_excel) - 1, 42)} методам"))
        populate_sheet(ws_best, best_rows_excel)

    seasonal_res_dir = os.path.join(base_dir, "Сезонные_окна_RABASAR", "results")
    for title, fname in (
        ("Сезоны — холодный старт", "season_coldstart_metrics.csv"),
        ("Сезоны — инвариантность", "season_speckle_invariance.csv"),
        ("Сезоны — покрытие в году", "season_annual_uptime_days.csv"),
    ):
        csv_p = os.path.join(seasonal_res_dir, fname)
        if os.path.isfile(csv_p):
            ws_sea = wb.create_sheet(_unique_sheet_title(wb, title))
            populate_sheet(ws_sea, load_csv_rows(csv_p))

    out_path = os.path.join(base_dir, "Таблица_оценки_методов_SAR.xlsx")
    wb.save(out_path)
    print(f"Локальная таблица сохранена: {out_path}")
    print(f"Листы: {[ws.title for ws in wb.worksheets]}")


if __name__ == "__main__":
    main()
