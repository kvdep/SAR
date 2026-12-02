# -*- coding: utf-8 -*-
"""Полный исполнительный скрипт выгрузки и оформления Google Таблицы:
1. Запись шапки и 32 проранжированных строк (Название метода | Скорость в секундах | Метрики начиная с Судей).
2. Оформление стилей (закрепление шапки, темно-синий заголовок, шрифты, автоподбор ширины).
3. Наложение градиентного условного форматирования (светло-зеленый -> светло-красный) и статусов Судьи 1.
4. Создание вкладок для Сводного бенчмарка и всех исследуемых сцен.
"""

from __future__ import annotations

import json
import os
import sys
import gspread

KEY_FILE = r"D:\ПРОФ\ВУЗ\ВТСК\ОМЕЛА GIT\src\parsers\dem_model\key.json"
SPREADSHEET_ID = "1YEs-cI4B9psDM4BgwuNZ_6riWJSGwavIZfLXkDCa6ak"

SCENE_TITLES = {
    "benevento": "Холмы и агроландшафт — Беневенто (GT)",
    "rome": "Плотная застройка — Рим (GT)",
    "serre_poncon": "Водохранилище и Альпы — Сер-Понсон (GT)",
    "forest": "Бореальный лес — Тверская область",
    "city": "Мегаполис и река — Москва СЗАО",
    "water": "Морская акватория — Черное море",
    "desert": "Полупустыня — Астраханская область",
    "mountain": "Высокогорный рельеф — Эльбрус",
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
        "Moran's I",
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
            round(float(m.get("moran_i", 0.0)), 4),
            round(float(m["psnr"]), 2) if m.get("psnr") is not None else "-",
            round(float(m["ssim"]), 3) if m.get("ssim") is not None else "-",
        ]
        rows.append(row)

    return rows

def apply_formatting(sh, ws, num_rows: int, num_cols: int):
    sheet_id = ws.id

    c_green = {"red": 0.78, "green": 0.93, "blue": 0.80, "alpha": 1.0}   # #c7ecd9
    c_yellow = {"red": 1.00, "green": 0.97, "blue": 0.78, "alpha": 1.0}  # #fff3cd
    c_red = {"red": 0.97, "green": 0.76, "blue": 0.76, "alpha": 1.0}     # #f8d7da

    requests = []

    # 1. Стилизация сетки, шапки и ячеек
    requests.extend([
        # Закрепление 1-й строки
        {
            "updateSheetProperties": {
                "properties": {
                    "sheetId": sheet_id,
                    "gridProperties": {
                        "frozenRowCount": 1
                    }
                },
                "fields": "gridProperties.frozenRowCount"
            }
        },
        # Темно-синяя шапка, белый жирный текст
        {
            "repeatCell": {
                "range": {
                    "sheetId": sheet_id,
                    "startRowIndex": 0,
                    "endRowIndex": 1,
                    "startColumnIndex": 0,
                    "endColumnIndex": num_cols
                },
                "cell": {
                    "userEnteredFormat": {
                        "backgroundColor": {"red": 0.11, "green": 0.22, "blue": 0.35},
                        "textFormat": {
                            "foregroundColor": {"red": 1.0, "green": 1.0, "blue": 1.0},
                            "bold": True,
                            "fontSize": 10
                        },
                        "horizontalAlignment": "CENTER",
                        "verticalAlignment": "MIDDLE",
                        "wrapStrategy": "WRAP"
                    }
                },
                "fields": "userEnteredFormat(backgroundColor,textFormat,horizontalAlignment,verticalAlignment,wrapStrategy)"
            }
        },
        # Выравнивание столбца названий методов (влево, полужирный)
        {
            "repeatCell": {
                "range": {
                    "sheetId": sheet_id,
                    "startRowIndex": 1,
                    "endRowIndex": num_rows,
                    "startColumnIndex": 0,
                    "endColumnIndex": 1
                },
                "cell": {
                    "userEnteredFormat": {
                        "horizontalAlignment": "LEFT",
                        "verticalAlignment": "MIDDLE",
                        "textFormat": {"fontSize": 9, "bold": True}
                    }
                },
                "fields": "userEnteredFormat(horizontalAlignment,verticalAlignment,textFormat)"
            }
        },
        # Выравнивание остальных колонок (по центру)
        {
            "repeatCell": {
                "range": {
                    "sheetId": sheet_id,
                    "startRowIndex": 1,
                    "endRowIndex": num_rows,
                    "startColumnIndex": 1,
                    "endColumnIndex": num_cols
                },
                "cell": {
                    "userEnteredFormat": {
                        "horizontalAlignment": "CENTER",
                        "verticalAlignment": "MIDDLE",
                        "textFormat": {"fontSize": 9}
                    }
                },
                "fields": "userEnteredFormat(horizontalAlignment,verticalAlignment,textFormat)"
            }
        },
    ])

    # 2. Правила для Вердикта Судьи 1 (столбец C, index 2)
    col_j1 = {
        "sheetId": sheet_id,
        "startRowIndex": 1,
        "endRowIndex": num_rows,
        "startColumnIndex": 2,
        "endColumnIndex": 3
    }
    requests.append({
        "addConditionalFormatRule": {
            "rule": {
                "ranges": [col_j1],
                "booleanRule": {
                    "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": "PASS"}]},
                    "format": {
                        "backgroundColor": c_green,
                        "textFormat": {"foregroundColor": {"red": 0.08, "green": 0.34, "blue": 0.14}, "bold": True}
                    }
                }
            },
            "index": 0
        }
    })
    for st in ["OVER_SMOOTH", "UNDER_SMOOTH"]:
        requests.append({
            "addConditionalFormatRule": {
                "rule": {
                    "ranges": [col_j1],
                    "booleanRule": {
                        "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": st}]},
                        "format": {
                            "backgroundColor": c_yellow,
                            "textFormat": {"foregroundColor": {"red": 0.52, "green": 0.39, "blue": 0.02}}
                        }
                    }
                },
                "index": 0
            }
        })
    for st in ["IDENTITY_DEGEN", "RATIO_EXPLODE", "BIAS_FAIL"]:
        requests.append({
            "addConditionalFormatRule": {
                "rule": {
                    "ranges": [col_j1],
                    "booleanRule": {
                        "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": st}]},
                        "format": {
                            "backgroundColor": c_red,
                            "textFormat": {"foregroundColor": {"red": 0.45, "green": 0.11, "blue": 0.14}, "bold": True}
                        }
                    }
                },
                "index": 0
            }
        })

    # 3. Градиенты для числовых метрик
    def add_grad_rule(col_idx: int, min_is_good: bool, midpoint_zero: bool = False):
        rng = {
            "sheetId": sheet_id,
            "startRowIndex": 1,
            "endRowIndex": num_rows,
            "startColumnIndex": col_idx,
            "endColumnIndex": col_idx + 1
        }
        if midpoint_zero:
            grad = {
                "minpoint": {"type": "MIN", "color": c_red},
                "midpoint": {"type": "NUMBER", "value": "0", "color": c_green},
                "maxpoint": {"type": "MAX", "color": c_red}
            }
        elif min_is_good:
            grad = {
                "minpoint": {"type": "MIN", "color": c_green},
                "midpoint": {"type": "PERCENTILE", "value": "50", "color": c_yellow},
                "maxpoint": {"type": "MAX", "color": c_red}
            }
        else:
            grad = {
                "minpoint": {"type": "MIN", "color": c_red},
                "midpoint": {"type": "PERCENTILE", "value": "50", "color": c_yellow},
                "maxpoint": {"type": "MAX", "color": c_green}
            }
        requests.append({
            "addConditionalFormatRule": {
                "rule": {
                    "ranges": [rng],
                    "gradientRule": grad
                },
                "index": len(requests)
            }
        })

    # Применение правил
    add_grad_rule(1, min_is_good=True)                     # Скорость (с)
    add_grad_rule(3, min_is_good=True)                     # Судья 2 RMSE (%)
    add_grad_rule(4, min_is_good=True)                     # Судья 2 MSE_ln
    add_grad_rule(5, min_is_good=False, midpoint_zero=True) # Судья 1 Bias (дБ)
    add_grad_rule(8, min_is_good=False, midpoint_zero=True) # Судья 1 d_rho
    add_grad_rule(9, min_is_good=False)                    # Оценка взглядов L
    add_grad_rule(10, min_is_good=False)                   # ENL
    add_grad_rule(11, min_is_good=False)                   # EPI
    add_grad_rule(12, min_is_good=False, midpoint_zero=True)# Bias (дБ)
    add_grad_rule(13, min_is_good=True)                    # SSI
    add_grad_rule(14, min_is_good=True)                    # SMPI
    add_grad_rule(16, min_is_good=False, midpoint_zero=True)# Moran's I (0 = идеал)
    add_grad_rule(17, min_is_good=False)                   # PSNR
    add_grad_rule(18, min_is_good=False)                   # SSIM

    # Автоподбор ширины колонок в конце
    requests.append({
        "autoResizeDimensions": {
            "dimensions": {
                "sheetId": sheet_id,
                "dimension": "COLUMNS",
                "startIndex": 0,
                "endIndex": num_cols
            }
        }
    })

    sh.batch_update({"requests": requests})
    print(f"  Форматирование успешно применено для листа '{ws.title}' (ID: {sheet_id}).")

def main():
    print("Подключение к Google Таблицам...")
    gc = gspread.service_account(filename=KEY_FILE)
    sh = gc.open_by_key(SPREADSHEET_ID)
    print(f"Таблица открыта: '{sh.title}'")

    # Загружаем данные
    with open("overall_average_eval_results.json", "r", encoding="utf-8") as f:
        overall_data = json.load(f)

    with open("all_scenes_eval_results.json", "r", encoding="utf-8") as f:
        all_scenes_data = json.load(f)

    # 1. Обновляем главный лист (Лист 1: Сводный бенчмарк по 8 полигонам)
    ws_main = sh.sheet1
    ws_main.update_title("Сводный бенчмарк (8 полигонов)")
    rows_main = prepare_rows(overall_data, ranking_key="judge2_mse_ln")
    if len(rows_main) > ws_main.row_count:
        ws_main.add_rows(len(rows_main) - ws_main.row_count + 10)
    ws_main.clear()
    ws_main.update(rows_main, value_input_option="USER_ENTERED")
    print(f"Записано {len(rows_main)} строк в '{ws_main.title}'.")
    apply_formatting(sh, ws_main, len(rows_main), len(rows_main[0]))

    # 2. Обновляем вкладки для каждой отдельной сцены
    excel_sheets = {"Сводный бенчмарк": rows_main}
    existing_sheets = {w.title: w for w in sh.worksheets()}
    for sc_id, sc_title in SCENE_TITLES.items():
        if sc_id not in all_scenes_data:
            continue
        sc_results = all_scenes_data[sc_id]
        rows_sc = prepare_rows(sc_results, ranking_key="judge2_mse_ln")
        excel_sheets[sc_title[:30]] = rows_sc

        if sc_title in existing_sheets:
            ws_sc = existing_sheets[sc_title]
            if len(rows_sc) > ws_sc.row_count:
                ws_sc.add_rows(len(rows_sc) - ws_sc.row_count + 10)
        else:
            ws_sc = sh.add_worksheet(title=sc_title, rows=max(60, len(rows_sc) + 10), cols=25)
            existing_sheets[sc_title] = ws_sc

        ws_sc.clear()
        ws_sc.update(rows_sc, value_input_option="USER_ENTERED")
        print(f"Записано {len(rows_sc)} строк в '{ws_sc.title}'.")
        apply_formatting(sh, ws_sc, len(rows_sc), len(rows_sc[0]))

    # 3. Отдельный лист: Методика расчета метрик
    from metrics_methodology import get_methodology_rows
    meth_title = "Методика расчета метрик"
    rows_meth = get_methodology_rows()
    excel_sheets[meth_title] = rows_meth

    if meth_title in existing_sheets:
        ws_meth = existing_sheets[meth_title]
    else:
        ws_meth = sh.add_worksheet(title=meth_title, rows=len(rows_meth) + 10, cols=6)
        existing_sheets[meth_title] = ws_meth
    ws_meth.clear()
    ws_meth.update(rows_meth, value_input_option="USER_ENTERED")
    sh.batch_update({
        "requests": [
            {
                "updateSheetProperties": {
                    "properties": {"sheetId": ws_meth.id, "gridProperties": {"frozenRowCount": 1}},
                    "fields": "gridProperties.frozenRowCount"
                }
            },
            {
                "repeatCell": {
                    "range": {"sheetId": ws_meth.id, "startRowIndex": 0, "endRowIndex": 1, "startColumnIndex": 0, "endColumnIndex": 4},
                    "cell": {
                        "userEnteredFormat": {
                            "backgroundColor": {"red": 0.11, "green": 0.22, "blue": 0.35},
                            "textFormat": {"foregroundColor": {"red": 1.0, "green": 1.0, "blue": 1.0}, "bold": True, "fontSize": 10},
                            "horizontalAlignment": "CENTER", "verticalAlignment": "MIDDLE", "wrapStrategy": "WRAP"
                        }
                    },
                    "fields": "userEnteredFormat(backgroundColor,textFormat,horizontalAlignment,verticalAlignment,wrapStrategy)"
                }
            },
            {
                "repeatCell": {
                    "range": {"sheetId": ws_meth.id, "startRowIndex": 1, "endRowIndex": len(rows_meth), "startColumnIndex": 0, "endColumnIndex": 4},
                    "cell": {"userEnteredFormat": {"verticalAlignment": "TOP", "wrapStrategy": "WRAP", "textFormat": {"fontSize": 9}}},
                    "fields": "userEnteredFormat(verticalAlignment,wrapStrategy,textFormat)"
                }
            },
            {
                "updateDimensionProperties": {
                    "range": {"sheetId": ws_meth.id, "dimension": "COLUMNS", "startIndex": 0, "endIndex": 1},
                    "properties": {"pixelSize": 180}, "fields": "pixelSize"
                }
            },
            {
                "updateDimensionProperties": {
                    "range": {"sheetId": ws_meth.id, "dimension": "COLUMNS", "startIndex": 1, "endIndex": 4},
                    "properties": {"pixelSize": 360}, "fields": "pixelSize"
                }
            }
        ]
    })
    print(f"Записано {len(rows_meth)} строк в '{ws_meth.title}'.")

    # 4. Экспорт в локальный Excel файл Таблица_оценки_методов_SAR.xlsx
    excel_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Таблица_оценки_методов_SAR.xlsx")
    try:
        import pandas as pd
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            for title, r_data in excel_sheets.items():
                df = pd.DataFrame(r_data[1:], columns=r_data[0])
                clean_title = title.replace(":", "_").replace("/", "_")[:31]
                df.to_excel(writer, sheet_name=clean_title, index=False)
        print(f"Экспорт в Excel завершен: {excel_path}")
    except Exception as e:
        print(f"Предупреждение при экспорте в Excel: {e}")

    print("\nВсе вкладки таблицы Google Sheets успешно сформированы и оформлены!")

if __name__ == "__main__":
    main()

