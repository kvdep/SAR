# -*- coding: utf-8 -*-
"""Экспорт локальной копии таблицы в формате Excel (.xlsx) со всеми 9 вкладками."""

import json
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

SCENE_TITLES = {
    "benevento": "Беневенто (Эталон GEE GT)",
    "rome": "Рим (Плотная застройка)",
    "serre_poncon": "Сер-Понсон (Водохранилище)",
    "forest": "Лес (Тверская область)",
    "city": "Город (Москва СЗАО)",
    "water": "Вода (Черное море)",
    "desert": "Полупустыня (Астрахань)",
    "mountain": "Эльбрус (Высокогорье)",
}

def prepare_rows(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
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
        "PSNR (дБ)",
        "SSIM",
    ]

    def sort_key(item):
        val = item[1].get(ranking_key, 999999.0)
        if val is None or not isinstance(val, (int, float)):
            return 999999.0
        return val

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
            round(float(m["psnr"]), 2) if m.get("psnr") is not None else "-",
            round(float(m["ssim"]), 3) if m.get("ssim") is not None else "-",
        ]
        rows.append(row)
    return rows

def populate_sheet(ws, rows):
    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=9)
    name_font = Font(name="Calibri", size=9, bold=True)
    align_center = Alignment(horizontal="center", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_wrap = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, row in enumerate(rows, 1):
        for c_idx, val in enumerate(row, 1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            if r_idx == 1:
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = align_wrap
            else:
                cell.font = name_font if c_idx == 1 else data_font
                cell.alignment = align_left if c_idx == 1 else align_center

    ws.freeze_panes = "A2"
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = max(max_len + 3, 10)

def main():
    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # Удалить пустой начальный лист

    with open("overall_average_eval_results.json", "r", encoding="utf-8") as f:
        overall_data = json.load(f)

    with open("all_scenes_eval_results.json", "r", encoding="utf-8") as f:
        all_scenes_data = json.load(f)

    # 1. Главный лист
    ws_main = wb.create_sheet("Сводный бенчмарк")
    rows_main = prepare_rows(overall_data, "judge2_mse_ln")
    populate_sheet(ws_main, rows_main)

    # 2. Листы по сценам
    for sc_id, sc_title in SCENE_TITLES.items():
        if sc_id in all_scenes_data:
            ws_sc = wb.create_sheet(sc_title[:31])  # макс 31 символ в названии листа Excel
            rows_sc = prepare_rows(all_scenes_data[sc_id], "judge2_mse_ln")
            populate_sheet(ws_sc, rows_sc)

    out_path = r"D:\ПРОФ\ВУЗ\ВТСК\SAR\Таблица_оценки_методов_SAR.xlsx"
    wb.save(out_path)
    print(f"Локальная таблица сохранена: {out_path}")

if __name__ == "__main__":
    main()
