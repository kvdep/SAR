# -*- coding: utf-8 -*-
"""Экспорт локальной копии таблицы оценки методов SAR в формате Excel (.xlsx).

Полностью соответствует структуре Google Таблицы (execute_sheet_update.py):
- сводный лист по 8 полигонам;
- 8 листов сцен с названиями в стиле "Холмы и агроландшафт — Беневенто (GT)";
- лист "Методика расчета метрик" с исчерпывающими пояснениями (включая состав эталона GEE GT);
- красные шапки #CC0000 (единый эталонный стиль), закрепление первой строки.
"""

import json
import os
import sys

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from benchmark_sorting import prepare_benchmark_rows

# Совпадает с SCENE_TITLES из execute_sheet_update.py (суффикс GT убран: vv_gt/vh_gt на реальных сценах не существует)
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


def _legacy_prepare_rows(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
    headers = [
        "Название метода",
        "Скорость (с)",
        "Вердикт Судьи 1",
        "Судья 2: RMSE (%)",
        "Судья 2: MSE_ln",
        "Судья 1: Bias (дБ)",
        "Судья 1: Var(ln r)",
        "Судья 1: Цель psi1(L)",
        "Судья 1: d_rho",
        "Оценка взглядов L",
        "ENL",
        "EPI",
        "Bias (дБ)",
        "SSI",
        "SMPI",
        "Var(r)",
        "Moran's I",
        "PSNR (дБ)",
        "SSIM",
    ]

    def sort_key(item):
        status = item[1].get("judge1_status", "")
        pass_order = 0 if status == "PASS" else 1
        val = item[1].get(ranking_key, 999999.0)
        if val is None or not isinstance(val, (int, float)):
            val = 999999.0
        return (pass_order, val)

    sorted_items = sorted(results_dict.items(), key=sort_key)
    rows = [headers]
    for fid, m in sorted_items:
        row = [
            m.get("name", fid),
            round(float(m.get("speed_sec", 0.0)), 4),
            str(m.get("judge1_status", "N/A")),
            round(float(m.get("judge2_rmse_pct", 0.0)), 2),
            round(float(m.get("judge2_mse_ln", 0.0)), 4),
            round(float(m.get("judge1_bias_db", 0.0)), 3),
            round(float(m.get("judge1_var_ln_r", 0.0)), 4),
            round(float(m.get("judge1_psi1_target", 0.0)), 4),
            round(float(m.get("judge1_d_rho", 0.0)), 4),
            round(float(m.get("looks_est", 0.0)), 2),
            round(float(m.get("enl", 0.0)), 2),
            round(float(m.get("epi", 0.0)), 3),
            round(float(m.get("bias_db", 0.0)), 3),
            round(float(m.get("ssi", 0.0)), 3),
            round(float(m.get("smpi", 0.0)), 3),
            round(float(min(m.get("ratio_var", 0.0), 999999.0)), 3),
            round(float(m.get("moran_i", 0.0)), 4),
            round(float(m["psnr"]), 2) if m.get("psnr") is not None else "-",
            round(float(m["ssim"]), 3) if m.get("ssim") is not None else "-",
        ]
        rows.append(row)
    return rows


def prepare_rows(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
    """Использует канонический порядок и сохраняет исходную точность метрик."""
    return prepare_benchmark_rows(results_dict)


HEADER_FILL = PatternFill(start_color="CC0000", end_color="CC0000", fill_type="solid")
HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")


def populate_sheet(ws, rows, wrap_first_row=True):
    data_font = Font(name="Calibri", size=9)
    name_font = Font(name="Calibri", size=9, bold=True)
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_wrap = Alignment(horizontal="center", vertical="center", wrap_text=True)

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

    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = max(max_len + 3, 10)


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
    ws_main = wb.create_sheet("Сводный бенчмарк (8 полигонов)")
    populate_sheet(ws_main, prepare_rows(overall_data, "judge2_mse_ln"))

    # 2. Листы по сценам (названия в стиле "Холмы и агроландшафт — Беневенто (GT)")
    for sc_id, sc_title in SCENE_TITLES.items():
        if sc_id in all_scenes_data:
            ws_sc = wb.create_sheet(sc_title[:31])  # лимит Excel: 31 символ
            populate_sheet(ws_sc, prepare_rows(all_scenes_data[sc_id], "judge2_mse_ln"))

    # 3. Лист методики (включая пояснение эталона GEE GT и суффикса "(GT)")
    from metrics_methodology import get_methodology_rows
    from google_sheets_sync import load_csv_rows

    ws_meth = wb.create_sheet("Методика расчета метрик")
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
                    ws_ab = wb.create_sheet(title[:31])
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
                    ws_ab = wb.create_sheet(title[:31])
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
                    ws_ab = wb.create_sheet(title[:31])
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
                    ws_ab = wb.create_sheet(title[:31])
                    populate_sheet(ws_ab, load_csv_rows(csv_p))

    all_best_csv = os.path.join(ablation_root, "all_42_methods_best.csv")
    if os.path.isfile(all_best_csv):
        best_rows_excel = load_csv_rows(all_best_csv)
        ws_best = wb.create_sheet(f"Лучшие по всем {max(len(best_rows_excel) - 1, 42)} методам"[:31])
        populate_sheet(ws_best, best_rows_excel)

    out_path = os.path.join(base_dir, "Таблица_оценки_методов_SAR.xlsx")
    wb.save(out_path)
    print(f"Локальная таблица сохранена: {out_path}")
    print(f"Листы: {[ws.title for ws in wb.worksheets]}")


if __name__ == "__main__":
    main()
