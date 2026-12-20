# -*- coding: utf-8 -*-
"""Программальная запись CSV-экспортов в существующую Google Таблицу."""

from __future__ import annotations

import math
import os
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SPREADSHEET_ID = "1YEs-cI4B9psDM4BgwuNZ_6riWJSGwavIZfLXkDCa6ak"
SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def load_csv_rows(path: str) -> List[List[Any]]:
    """Читает экспорт CSV и преобразует числовые ячейки обратно в числа для Sheets."""
    import csv

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.reader(handle))
    rows: List[List[Any]] = []
    for row_index, row in enumerate(raw_rows):
        if row_index == 0:
            rows.append(row)
            continue
        typed: List[Any] = []
        for value in row:
            if value == "":
                typed.append("")
                continue
            if "_" in value:
                typed.append(value)
                continue
            try:
                number = float(value)
            except ValueError:
                typed.append(value)
                continue
            typed.append(number if math.isfinite(number) else value)
        rows.append(typed)
    return rows


def _column_name(index: int) -> str:
    result = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


def _quoted_range(title: str, rows: int, columns: int) -> str:
    escaped = title.replace("'", "''")
    return f"'{escaped}'!A1:{_column_name(columns)}{rows}"


def _cell_matches(expected: Any, actual: Any) -> bool:
    if expected == "":
        return actual in (None, "")
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            return False
        return math.isclose(float(expected), float(actual), rel_tol=1e-12, abs_tol=1e-12)
    return str(expected) == str(actual)


def verify_sheet_values(expected: Sequence[Sequence[Any]], actual: Sequence[Sequence[Any]]) -> Tuple[int, int]:
    """Сравнивает все ячейки, учитывая, что API Sheets отбрасывает хвостовые пустые ячейки."""
    row_count = len(expected)
    column_count = max((len(row) for row in expected), default=0)
    checked = 0
    for row_index in range(row_count):
        actual_row = actual[row_index] if row_index < len(actual) else []
        expected_row = expected[row_index]
        for column_index in range(column_count):
            expected_value = expected_row[column_index] if column_index < len(expected_row) else ""
            actual_value = actual_row[column_index] if column_index < len(actual_row) else None
            checked += 1
            if not _cell_matches(expected_value, actual_value):
                raise ValueError(
                    f"Google Sheets read-back mismatch at row={row_index + 1}, "
                    f"column={column_index + 1}: expected={expected_value!r}, actual={actual_value!r}"
                )
    return row_count, checked


def _key_file() -> str:
    configured = os.environ.get("SAR_GOOGLE_SHEETS_KEY_FILE")
    if configured and os.path.isfile(configured):
        return configured
    raise FileNotFoundError(
        "Не найден service-account key. Задайте переменную окружения SAR_GOOGLE_SHEETS_KEY_FILE "
        "с путём к JSON-ключу сервисного аккаунта; содержимое ключа не выводится."
    )


def _number_format_for_header(header: Any) -> Tuple[str, str] | None:
    """Возвращает кортеж (numberFormat.type, pattern) для Google Sheets API."""
    key = str(header).lower()
    if "pass_rate" in key or "pass_fraction" in key:
        return ("PERCENT", "0.0%")
    if any(token in key for token in (
        "temporal_count", "patch_size", "overlap", "crop_px", "tile_count", "scene_count",
        "completed_runs", "skipped_runs", "pass_count", "win",
    )):
        return ("NUMBER", "0")
    if any(token in key for token in ("judge2_rmse_pct", "rmse", "psnr", "enl", "looks_est", "взглядов")):
        return ("NUMBER", "0.00")
    if any(token in key for token in (
        "скор", "judge1_score", "mse_ln", "var(ln r)", "judge1_var_ln_r",
        "psi1", "rho_s", "d_rho", "moran",
    )):
        return ("NUMBER", "0.0000")
    if any(token in key for token in ("elapsed_seconds", "speed", "скорость", "time_ms")):
        return ("NUMBER", "0.0000")
    if any(token in key for token in (
        "bias_db", "bias_vv", "bias_vh", "bias (", "fire_drop",
        "epi", "ssi", "smpi", "ratio_var", "var(r)", "ssim",
    )):
        return ("NUMBER", "0.000")
    return None


def _format_requests(sheet_id: int, title: str, rows: Sequence[Sequence[Any]]) -> List[Dict[str, Any]]:
    column_count = max((len(row) for row in rows), default=1)
    row_count = len(rows)
    requests: List[Dict[str, Any]] = []
    requests.append({
        "updateSheetProperties": {
            "properties": {"sheetId": sheet_id, "gridProperties": {"frozenRowCount": 1}},
            "fields": "gridProperties.frozenRowCount",
        }
    })
    requests.append({
        "repeatCell": {
            "range": {"sheetId": sheet_id, "startRowIndex": 0, "endRowIndex": 1,
                      "startColumnIndex": 0, "endColumnIndex": column_count},
            "cell": {"userEnteredFormat": {
                "backgroundColor": {"red": 0.8, "green": 0.0, "blue": 0.0},
                "textFormat": {"foregroundColor": {"red": 1.0, "green": 1.0, "blue": 1.0}, "bold": True, "fontSize": 10},
                "horizontalAlignment": "CENTER", "verticalAlignment": "MIDDLE", "wrapStrategy": "WRAP",
            }},
            "fields": "userEnteredFormat(backgroundColor,textFormat,horizontalAlignment,verticalAlignment,wrapStrategy)",
        }
    })
    if row_count <= 1:
        requests.append({
            "autoResizeDimensions": {"dimensions": {"sheetId": sheet_id, "dimension": "COLUMNS",
                                                      "startIndex": 0, "endIndex": column_count}}
        })
        return requests

    requests.append({
        "repeatCell": {
            "range": {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                      "startColumnIndex": 0, "endColumnIndex": column_count},
            "cell": {"userEnteredFormat": {"verticalAlignment": "MIDDLE", "textFormat": {"fontSize": 9}}},
            "fields": "userEnteredFormat(verticalAlignment,textFormat)",
        }
    })
    headers = rows[0] if rows else []
    for column_index, header in enumerate(headers):
        fmt_spec = _number_format_for_header(header)
        if fmt_spec:
            fmt_type, pattern = fmt_spec
            requests.append({
                "repeatCell": {
                    "range": {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                              "startColumnIndex": column_index, "endColumnIndex": column_index + 1},
                    "cell": {"userEnteredFormat": {"numberFormat": {"type": fmt_type, "pattern": pattern}}},
                    "fields": "userEnteredFormat.numberFormat",
                }
            })

    is_benchmark = bool(headers and headers[0] == "Название метода")
    if is_benchmark:
        requests.append({
            "repeatCell": {
                "range": {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                          "startColumnIndex": 0, "endColumnIndex": 1},
                "cell": {"userEnteredFormat": {"horizontalAlignment": "LEFT", "textFormat": {"fontSize": 9, "bold": True}}},
                "fields": "userEnteredFormat(horizontalAlignment,textFormat)",
            }
        })
        requests.append({
            "repeatCell": {
                "range": {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                          "startColumnIndex": 1, "endColumnIndex": 2},
                "cell": {"userEnteredFormat": {"horizontalAlignment": "CENTER"}},
                "fields": "userEnteredFormat.horizontalAlignment",
            }
        })
        verdict_range = {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                         "startColumnIndex": 1, "endColumnIndex": 2}
        for status, color in (
            ("PASS", {"red": 0.78, "green": 0.93, "blue": 0.80}),
            ("MIXED", {"red": 0.84, "green": 0.90, "blue": 0.98}),
            ("OVER_SMOOTH", {"red": 1.0, "green": 0.97, "blue": 0.78}),
            ("UNDER_SMOOTH", {"red": 1.0, "green": 0.97, "blue": 0.78}),
            ("BIAS_FAIL", {"red": 0.97, "green": 0.76, "blue": 0.76}),
            ("RATIO_EXPLODE", {"red": 0.97, "green": 0.76, "blue": 0.76}),
            ("NAN_OUTPUT", {"red": 0.97, "green": 0.76, "blue": 0.76}),
            ("IDENTITY_DEGEN", {"red": 0.97, "green": 0.76, "blue": 0.76}),
        ):
            requests.append({
                "addConditionalFormatRule": {
                    "rule": {"ranges": [verdict_range], "booleanRule": {
                        "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": status}]},
                        "format": {"backgroundColor": color},
                    }},
                    "index": 0,
                }
            })
        rule_index = 0

        def add_gradient(column_index: int, min_is_good: bool, midpoint_zero: bool = False, midpoint_one: bool = False) -> None:
            nonlocal rule_index
            rng = {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                   "startColumnIndex": column_index, "endColumnIndex": column_index + 1}
            if midpoint_zero:
                gradient = {
                    "minpoint": {"type": "MIN", "color": {"red": 0.97, "green": 0.76, "blue": 0.76}},
                    "midpoint": {"type": "NUMBER", "value": "0", "color": {"red": 0.78, "green": 0.93, "blue": 0.80}},
                    "maxpoint": {"type": "MAX", "color": {"red": 0.97, "green": 0.76, "blue": 0.76}},
                }
            elif midpoint_one:
                gradient = {
                    "minpoint": {"type": "MIN", "color": {"red": 0.97, "green": 0.76, "blue": 0.76}},
                    "midpoint": {"type": "NUMBER", "value": "1", "color": {"red": 0.78, "green": 0.93, "blue": 0.80}},
                    "maxpoint": {"type": "MAX", "color": {"red": 0.97, "green": 0.76, "blue": 0.76}},
                }
            elif min_is_good:
                gradient = {
                    "minpoint": {"type": "MIN", "color": {"red": 0.78, "green": 0.93, "blue": 0.80}},
                    "midpoint": {"type": "PERCENTILE", "value": "50", "color": {"red": 1.0, "green": 0.97, "blue": 0.78}},
                    "maxpoint": {"type": "MAX", "color": {"red": 0.97, "green": 0.76, "blue": 0.76}},
                }
            else:
                gradient = {
                    "minpoint": {"type": "MIN", "color": {"red": 0.97, "green": 0.76, "blue": 0.76}},
                    "midpoint": {"type": "PERCENTILE", "value": "50", "color": {"red": 1.0, "green": 0.97, "blue": 0.78}},
                    "maxpoint": {"type": "MAX", "color": {"red": 0.78, "green": 0.93, "blue": 0.80}},
                }
            requests.append({"addConditionalFormatRule": {"rule": {"ranges": [rng], "gradientRule": gradient}, "index": rule_index}})
            rule_index += 1

        # Привязываем градиент по имени заголовка; константы полигона (L, psi1(L), rho_s) не раскрашиваем.
        # EPI -> больше = лучше (сохранение границ); Var(r) не монотонна (цель 1/L), поэтому без монотонного градиента.
        header_gradient_specs = {
            "Судья 2: RMSE (%)": (True, False, False),
            "Судья 2: MSE_ln": (True, False, False),
            "Скорость (с)": (True, False, False),
            "Судья 1: Скор [0..1]": (False, False, False),
            "Судья 1: Bias (дБ)": (False, True, False),
            "Судья 1: d_rho": (False, True, False),
            "ENL": (False, False, False),
            "EPI": (False, False, False),
            "Bias (дБ)": (False, True, False),
            "SSI": (True, False, False),
            "SMPI": (True, False, False),
            "Moran's I": (False, True, False),
            "VH: Скор Судьи 1": (False, False, False),
            "VH: Судья 2 RMSE (%)": (True, False, False),
            "VH: Bias (дБ)": (False, True, False),
            "PSNR (дБ)": (False, False, False),
            "SSIM": (False, False, False),
        }
        for column_index, header in enumerate(headers):
            spec = header_gradient_specs.get(str(header))
            if spec is not None:
                add_gradient(column_index, *spec)
    else:
        for column_index, header in enumerate(headers):
            if str(header).lower() not in ("judge1_status", "default_status", "best_status"):
                continue
            verdict_range = {"sheetId": sheet_id, "startRowIndex": 1, "endRowIndex": row_count,
                             "startColumnIndex": column_index, "endColumnIndex": column_index + 1}
            for status, color in (
                ("PASS", {"red": 0.78, "green": 0.93, "blue": 0.80}),
                ("MIXED", {"red": 0.84, "green": 0.90, "blue": 0.98}),
                ("OVER_SMOOTH", {"red": 1.0, "green": 0.97, "blue": 0.78}),
                ("UNDER_SMOOTH", {"red": 1.0, "green": 0.97, "blue": 0.78}),
                ("BIAS_FAIL", {"red": 0.97, "green": 0.76, "blue": 0.76}),
                ("RATIO_EXPLODE", {"red": 0.97, "green": 0.76, "blue": 0.76}),
                ("NAN_OUTPUT", {"red": 0.97, "green": 0.76, "blue": 0.76}),
                ("IDENTITY_DEGEN", {"red": 0.97, "green": 0.76, "blue": 0.76}),
            ):
                requests.append({
                    "addConditionalFormatRule": {
                        "rule": {"ranges": [verdict_range], "booleanRule": {
                            "condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": status}]},
                            "format": {"backgroundColor": color},
                        }},
                        "index": 0,
                    }
                })
    requests.append({
        "autoResizeDimensions": {"dimensions": {"sheetId": sheet_id, "dimension": "COLUMNS",
                                                  "startIndex": 0, "endIndex": column_count}}
    })
    return requests


def sync_google_sheets(
    tables: Mapping[str, Sequence[Sequence[Any]]],
    spreadsheet_id: str = SPREADSHEET_ID,
    remove_titles: Iterable[str] = (),
) -> Dict[str, Tuple[int, int]]:
    """Обновляет только переданные листы, после каждой записи сверяет чтение с CSV-данными."""
    from google.oauth2.service_account import Credentials
    from googleapiclient.discovery import build
    import httplib2
    import google_auth_httplib2

    credentials = Credentials.from_service_account_file(_key_file(), scopes=SCOPES)
    ca_certs = os.environ.get("SSL_CERT_FILE")
    if ca_certs and os.path.isfile(ca_certs):
        http = google_auth_httplib2.AuthorizedHttp(credentials, http=httplib2.Http(ca_certs=ca_certs))
        service = build("sheets", "v4", http=http, cache_discovery=False)
    else:
        service = build("sheets", "v4", credentials=credentials, cache_discovery=False)
    api = service.spreadsheets()
    response = api.get(
        spreadsheetId=spreadsheet_id,
        fields="spreadsheetId,properties(title),sheets(properties(sheetId,title,gridProperties),conditionalFormats)",
    ).execute()
    sheet_meta = response.get("sheets", [])
    sheet_by_title = {item["properties"]["title"]: item for item in sheet_meta}
    print(f"Google Sheets: {response.get('properties', {}).get('title')}; листов={len(sheet_meta)}")

    results: Dict[str, Tuple[int, int]] = {}
    format_requests: List[Dict[str, Any]] = []
    for title, rows in tables.items():
        if not rows:
            raise ValueError(f"Таблица '{title}' не содержит строк")
        column_count = max(len(row) for row in rows)
        row_count = len(rows)
        sheet = sheet_by_title.get(title)
        if sheet is None:
            created = api.batchUpdate(spreadsheetId=spreadsheet_id, body={"requests": [{
                "addSheet": {"properties": {"title": title, "gridProperties": {
                    "rowCount": max(100, row_count + 10), "columnCount": max(20, column_count)
                }}}
            }]}).execute()
            sheet_id = created["replies"][0]["addSheet"]["properties"]["sheetId"]
            sheet = {"properties": {"sheetId": sheet_id, "title": title,
                                     "gridProperties": {"rowCount": max(100, row_count + 10), "columnCount": max(20, column_count)}}}
            sheet_by_title[title] = sheet
        properties = sheet["properties"]
        sheet_id = properties["sheetId"]
        grid = properties.get("gridProperties", {})
        if grid.get("rowCount", 0) < row_count or grid.get("columnCount", 0) < column_count:
            api.batchUpdate(spreadsheetId=spreadsheet_id, body={"requests": [{
                "updateSheetProperties": {"properties": {"sheetId": sheet_id, "gridProperties": {
                    "rowCount": max(row_count + 10, grid.get("rowCount", 0)),
                    "columnCount": max(column_count, grid.get("columnCount", 0)),
                }}, "fields": "gridProperties.rowCount,gridProperties.columnCount"}
            }]}).execute()

        target_range = _quoted_range(title, row_count, column_count)
        escaped_title = title.replace("'", "''")
        api.values().clear(spreadsheetId=spreadsheet_id, range=f"'{escaped_title}'!A:ZZ", body={}).execute()
        api.values().update(
            spreadsheetId=spreadsheet_id,
            range=f"'{escaped_title}'!A1",
            valueInputOption="RAW",
            body={"values": [list(row) for row in rows]},
        ).execute()

        actual_response = api.values().get(
            spreadsheetId=spreadsheet_id,
            range=target_range,
            valueRenderOption="UNFORMATTED_VALUE",
        ).execute()
        results[title] = verify_sheet_values(rows, actual_response.get("values", []))

        old_rules = sheet.get("conditionalFormats", [])
        for rule_index in reversed(range(len(old_rules))):
            format_requests.append({"deleteConditionalFormatRule": {"sheetId": sheet_id, "index": rule_index}})
        # Сбрасываем устаревшее форматирование ячеек за пределами актуальной таблицы
        format_requests.append({
            "repeatCell": {
                "range": {"sheetId": sheet_id},
                "cell": {},
                "fields": "userEnteredFormat",
            }
        })
        format_requests.extend(_format_requests(sheet_id, title, rows))
        print(f"Записан и прочитан лист '{title}': {row_count}x{column_count}, ячеек сверено={results[title][1]}")

    for title in remove_titles:
        sheet = sheet_by_title.get(title)
        if sheet is not None:
            format_requests.append({"deleteSheet": {"sheetId": sheet["properties"]["sheetId"]}})
    if format_requests:
        api.batchUpdate(spreadsheetId=spreadsheet_id, body={"requests": format_requests}).execute()
    return results
