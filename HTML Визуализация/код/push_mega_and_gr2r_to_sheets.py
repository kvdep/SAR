# -*- coding: utf-8 -*-
"""Безопасная отправка результатов мега-абляции 61 денойзера и экстенсивной абляции 42.12 GR2R в Google Sheets.

Создаёт/обновляет ТОЛЬКО 3 новых выделенных листа (`remove_titles=()`), не трогая существующие 32 листа:
- `Абляция RABASAR — все 61 денойзер` (122 конфига)
- `Абляция 42.12 GR2R — экстенсивная` (56 конфигов)
- `Абляция 42.12 GR2R — обучение DL` (5 чекпоинтов)
"""

from __future__ import annotations

import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from google_sheets_sync import load_csv_rows, sync_google_sheets


def _latest_run_file(ab_dir: str, prefix: str, filename: str) -> str:
    candidates = sorted(
        d for d in os.listdir(ab_dir)
        if d.startswith(prefix) and os.path.isfile(os.path.join(ab_dir, d, filename))
    )
    if not candidates:
        raise FileNotFoundError(f"Не найдена директория {prefix}*/{filename} в {ab_dir}")
    return os.path.join(ab_dir, candidates[-1], filename)


def main() -> None:
    ab = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    specs = [
        ("Абляция RABASAR — все 61 денойзер", _latest_run_file(ab, "rabasar_mega_run_", "rabasar_all_61_denoisers_122cfg_summary.csv")),
        ("Абляция 42.12 GR2R — экстенсивная", _latest_run_file(ab, "gr2r_ext_run_", "gr2r_ext_56cfg_summary.csv")),
        ("Абляция 42.12 GR2R — обучение DL", os.path.join(ab, "gr2r_dl_training_audit.csv")),
    ]
    tables = {}
    for title, path in specs:
        if os.path.isfile(path):
            tables[title] = load_csv_rows(path)
            print(f"[CSV] '{title}' <- {path} ({len(tables[title])} строк)", flush=True)
    verified = sync_google_sheets(tables, remove_titles=())
    print(f"[OK] Google Sheets обновлены БЕЗ затирания старых листов: {list(verified.keys())}", flush=True)


if __name__ == "__main__":
    main()
