# -*- coding: utf-8 -*-
"""Модуль экспорта результатов бенчмарка 32 алгоритмов SAR
в Google Таблицу с условным форматированием (градиент светло-зеленый -> светло-красный).
"""

from __future__ import annotations

import json
import os
import sys
from benchmark_sorting import prepare_benchmark_rows
from google_sheets_sync import load_csv_rows, sync_google_sheets

SPREADSHEET_ID = "1YEs-cI4B9psDM4BgwuNZ_6riWJSGwavIZfLXkDCa6ak"

def _legacy_build_sheets_payload(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
    """Формирует строки таблицы, отсортированные по ключевой метрике (по возрастанию ошибки MSE_ln)."""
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

    # Сортировка: наименьший MSE_ln идет первым (ошибочные/взрывные методы в конце)
    def sort_key(item):
        status = item[1].get("judge1_status", "")
        pass_order = 0 if status == "PASS" else 1
        val = item[1].get(ranking_key, 999999.0)
        # Обработка NaN / None / inf
        if val is None or not (isinstance(val, (int, float))):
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
            round(float(m["psnr"]), 2) if m.get("psnr") is not None else "-",
            round(float(m["ssim"]), 3) if m.get("ssim") is not None else "-",
        ]
        rows.append(row)

    return rows


def build_sheets_payload(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
    """Использует общий порядок и не округляет значения после расчёта метрик."""
    return prepare_benchmark_rows(results_dict)

def generate_conditional_formatting_requests(sheet_id: int, num_rows: int):
    """Создает набор правил градиентной и категориальной раскраски столбцов таблицы."""
    # Цвета (RGBA нормализованные 0.0 - 1.0)
    c_green = {"red": 0.78, "green": 0.93, "blue": 0.80, "alpha": 1.0}   # #c7ecd9 (светло-зеленый)
    c_yellow = {"red": 1.00, "green": 0.97, "blue": 0.78, "alpha": 1.0}  # #fff3cd (светло-желтый)
    c_red = {"red": 0.97, "green": 0.76, "blue": 0.76, "alpha": 1.0}     # #f8d7da (светло-красный)

    requests = []

    # 1. Очистка старых правил условного форматирования на листе
    # (Выполняется через clearBasicFilter или перезапись)

    # 2. Правила для Вердикта Судьи 1 (столбец B, index 1)
    col_j1 = {
        "sheetId": sheet_id,
        "startRowIndex": 1,
        "endRowIndex": num_rows,
        "startColumnIndex": 1,
        "endColumnIndex": 2
    }
    # PASS -> Светло-зеленый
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
    # OVER_SMOOTH / UNDER_SMOOTH -> Светло-желтый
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
    # IDENTITY_DEGEN / RATIO_EXPLODE / BIAS_FAIL -> Светло-красный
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

    # Функция добавления 2/3-точечного градиента
    def add_gradient(col_idx: int, min_is_good: bool, midpoint_zero: bool = False):
        rng = {
            "sheetId": sheet_id,
            "startRowIndex": 1,
            "endRowIndex": num_rows,
            "startColumnIndex": col_idx,
            "endColumnIndex": col_idx + 1
        }
        if midpoint_zero:
            # 0.00 - это идеал (зеленый), а отклонения в обе стороны - красные
            grad = {
                "minpoint": {"type": "MIN", "color": c_red},
                "midpoint": {"type": "NUMBER", "value": "0", "color": c_green},
                "maxpoint": {"type": "MAX", "color": c_red}
            }
        elif min_is_good:
            # Мин = хорошо (зеленый), Макс = плохо (красный)
            grad = {
                "minpoint": {"type": "MIN", "color": c_green},
                "midpoint": {"type": "PERCENTILE", "value": "50", "color": c_yellow},
                "maxpoint": {"type": "MAX", "color": c_red}
            }
        else:
            # Макс = хорошо (зеленый), Мин = плохо (красный)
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

    # Применение градиентов по столбцам:
    # Столбец C (индекс 2): Судья 2 RMSE (%) -> меньше = лучше
    add_gradient(2, min_is_good=True)
    # Столбец D (индекс 3): Судья 2 MSE_ln -> меньше = лучше
    add_gradient(3, min_is_good=True)
    # Столбец E (индекс 4): Скорость (с) -> меньше = лучше
    add_gradient(4, min_is_good=True)
    # Столбец F (индекс 5): Судья 1 Bias (дБ) -> 0.00 = идеал
    add_gradient(5, min_is_good=False, midpoint_zero=True)
    # Столбец I (индекс 8): Судья 1 d_rho -> 0.00 = идеал
    add_gradient(8, min_is_good=False, midpoint_zero=True)
    # Столбец J (индекс 9): Оценка взглядов L -> больше = лучше
    add_gradient(9, min_is_good=False)
    # Столбец K (индекс 10): ENL -> больше = лучше
    add_gradient(10, min_is_good=False)
    # Столбец L (индекс 11): EPI -> больше = лучше
    add_gradient(11, min_is_good=False)
    # Столбец M (индекс 12): Bias (дБ) -> 0.00 = идеал
    add_gradient(12, min_is_good=False, midpoint_zero=True)
    # Столбец N (индекс 13): SSI -> меньше = лучше
    add_gradient(13, min_is_good=True)
    # Столбец O (индекс 14): SMPI -> меньше = лучше
    add_gradient(14, min_is_good=True)
    # Столбец Q (индекс 16): Moran's I -> 0 = идеал
    add_gradient(16, min_is_good=False, midpoint_zero=True)
    # Столбец R (индекс 17): PSNR -> больше = лучше
    add_gradient(17, min_is_good=False)
    # Столбец S (индекс 18): SSIM -> больше = лучше
    add_gradient(18, min_is_good=False)

    return requests

def format_sheet_styles(sheet_id: int, num_rows: int, num_cols: int):
    """Форматирует шапку таблицы (жирный текст, темный фон, закрепление первой строки)."""
    return [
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
        # Стиль шапки: темно-синий фон, белый жирный текст, центрирование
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
                        "backgroundColor": {"red": 0.12, "green": 0.23, "blue": 0.36},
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
        # Стиль строк данных: шрифт 10, центрирование числовых колонок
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
        # Левое выравнивание для названий методов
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
        # Автоподбор ширины столбцов
        {
            "autoResizeDimensions": {
                "dimensions": {
                    "sheetId": sheet_id,
                    "dimension": "COLUMNS",
                    "startIndex": 0,
                    "endIndex": num_cols
                }
            }
        }
    ]
