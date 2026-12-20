# -*- coding: utf-8 -*-
"""Модуль экспорта результатов бенчмарка алгоритмов SAR в Google Таблицу."""

from __future__ import annotations

from typing import Optional, Sequence

from benchmark_sorting import BENCHMARK_HEADERS, prepare_benchmark_rows

SPREADSHEET_ID = "1YEs-cI4B9psDM4BgwuNZ_6riWJSGwavIZfLXkDCa6ak"


def build_sheets_payload(results_dict: dict, ranking_key: str = "judge2_mse_ln"):
    """Использует общий порядок и не округляет значения после расчёта метрик."""
    return prepare_benchmark_rows(results_dict)


def generate_conditional_formatting_requests(
    sheet_id: int,
    num_rows: int,
    headers: Optional[Sequence[str]] = None,
):
    """Создает набор правил градиентной и категориальной раскраски по именам заголовков."""
    c_green = {"red": 0.78, "green": 0.93, "blue": 0.80, "alpha": 1.0}
    c_blue = {"red": 0.84, "green": 0.90, "blue": 0.98, "alpha": 1.0}
    c_yellow = {"red": 1.00, "green": 0.97, "blue": 0.78, "alpha": 1.0}
    c_red = {"red": 0.97, "green": 0.76, "blue": 0.76, "alpha": 1.0}

    cols = list(headers) if headers is not None else list(BENCHMARK_HEADERS)
    requests = []
    if num_rows <= 1:
        return requests

    verdict_idx = cols.index("Вердикт Судьи 1") if "Вердикт Судьи 1" in cols else 1
    col_j1 = {
        "sheetId": sheet_id,
        "startRowIndex": 1,
        "endRowIndex": num_rows,
        "startColumnIndex": verdict_idx,
        "endColumnIndex": verdict_idx + 1,
    }
    for st, bg, fg, is_bold in (
        ("PASS", c_green, {"red": 0.08, "green": 0.34, "blue": 0.14}, True),
        ("MIXED", c_blue, {"red": 0.10, "green": 0.25, "blue": 0.50}, True),
        ("OVER_SMOOTH", c_yellow, {"red": 0.52, "green": 0.39, "blue": 0.02}, False),
        ("UNDER_SMOOTH", c_yellow, {"red": 0.52, "green": 0.39, "blue": 0.02}, False),
        ("IDENTITY_DEGEN", c_red, {"red": 0.45, "green": 0.11, "blue": 0.14}, True),
        ("RATIO_EXPLODE", c_red, {"red": 0.45, "green": 0.11, "blue": 0.14}, True),
        ("NAN_OUTPUT", c_red, {"red": 0.45, "green": 0.11, "blue": 0.14}, True),
        ("BIAS_FAIL", c_red, {"red": 0.45, "green": 0.11, "blue": 0.14}, True),
    ):
        requests.append({
            "addConditionalFormatRule": {
                "rule": {
                    "ranges": [col_j1],
                    "booleanRule": {
                        "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": st}]},
                        "format": {
                            "backgroundColor": bg,
                            "textFormat": {"foregroundColor": fg, "bold": is_bold},
                        },
                    },
                },
                "index": 0,
            }
        })

    def add_gradient(col_idx: int, min_is_good: bool, midpoint_zero: bool = False):
        rng = {
            "sheetId": sheet_id,
            "startRowIndex": 1,
            "endRowIndex": num_rows,
            "startColumnIndex": col_idx,
            "endColumnIndex": col_idx + 1,
        }
        if midpoint_zero:
            grad = {
                "minpoint": {"type": "MIN", "color": c_red},
                "midpoint": {"type": "NUMBER", "value": "0", "color": c_green},
                "maxpoint": {"type": "MAX", "color": c_red},
            }
        elif min_is_good:
            grad = {
                "minpoint": {"type": "MIN", "color": c_green},
                "midpoint": {"type": "PERCENTILE", "value": "50", "color": c_yellow},
                "maxpoint": {"type": "MAX", "color": c_red},
            }
        else:
            grad = {
                "minpoint": {"type": "MIN", "color": c_red},
                "midpoint": {"type": "PERCENTILE", "value": "50", "color": c_yellow},
                "maxpoint": {"type": "MAX", "color": c_green},
            }
        requests.append({
            "addConditionalFormatRule": {
                "rule": {"ranges": [rng], "gradientRule": grad},
                "index": len(requests),
            }
        })

    header_specs = {
        "Судья 2: RMSE (%)": (True, False),
        "Судья 2: MSE_ln": (True, False),
        "Скорость (с)": (True, False),
        "Судья 1: Скор [0..1]": (False, False),
        "Судья 1: Bias (дБ)": (False, True),
        "Судья 1: d_rho": (False, True),
        "ENL": (False, False),
        "EPI": (False, False),
        "Bias (дБ)": (False, True),
        "SSI": (True, False),
        "SMPI": (True, False),
        "Moran's I": (False, True),
        "VH: Скор Судьи 1": (False, False),
        "VH: Судья 2 RMSE (%)": (True, False),
        "VH: Bias (дБ)": (False, True),
        "PSNR (дБ)": (False, False),
        "SSIM": (False, False),
    }
    for idx, name in enumerate(cols):
        spec = header_specs.get(str(name))
        if spec is not None:
            add_gradient(idx, min_is_good=spec[0], midpoint_zero=spec[1])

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
