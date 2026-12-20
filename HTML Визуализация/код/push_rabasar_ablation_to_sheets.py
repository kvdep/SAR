# -*- coding: utf-8 -*-
"""Безопасная отправка результатов глубокой абляции RABASAR в Google Sheets.

Гарантии сохранности пользовательских правок:
1. Создаёт/обновляет ТОЛЬКО 4 новых выделенных листа RABASAR:
   - `Абляция RABASAR — сводка`
   - `Абляция RABASAR — утечка и DL`
   - `Абляция RABASAR — границы и пожар`
   - `Абляция RABASAR — обучение DL`
2. Не удаляет, не очищает и не изменяет ни один из существующих листов
   (`Предисловие QA`, `Методика расчета метрик`, `Сводный бенчмарк (8 полигонов)` и др.),
   полностью сохраняя пользовательские комментарии и новые вкладки.
"""

from __future__ import annotations

import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from google_sheets_sync import load_csv_rows, sync_google_sheets


PROTECTED_EXISTING_TABS = {
    "Предисловие QA",
    "Методика расчета метрик",
    "Сводный бенчмарк (8 полигонов)",
}


def main() -> None:
    ab_root = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")
    manifest_p = os.path.join(ab_root, "latest_rabasar_deep_run.json")
    if not os.path.isfile(manifest_p):
        raise FileNotFoundError(f"Не найден манифест абляции: {manifest_p}")
    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Абляция не завершена: status={manifest.get('status')}")

    run_dir = os.path.join(PROJECT_DIR, manifest["output_dir"])
    tables = {}
    specs = [
        ("Абляция RABASAR — сводка", os.path.join(run_dir, "rabasar_deep_summary.csv")),
        ("Абляция RABASAR — утечка и DL", os.path.join(run_dir, "rabasar_dl_leakage_comparison.csv")),
        ("Абляция RABASAR — границы и пожар", os.path.join(run_dir, "rabasar_edge_and_fire_audit.csv")),
        ("Абляция RABASAR — обучение DL", os.path.join(ab_root, "rabasar_dl_training_audit.csv")),
    ]
    for title, path in specs:
        assert title not in PROTECTED_EXISTING_TABS, f"Запрещено перезаписывать защищённый лист {title}!"
        if os.path.isfile(path):
            tables[title] = load_csv_rows(path)
            print(f"[CSV] Загружен для отправки: '{title}' <- {path} ({len(tables[title])} строк)", flush=True)

    verified = sync_google_sheets(tables, remove_titles=())
    print(f"[OK] Google Sheets обновлены БЕЗ затирания существующих листов/комментариев: {list(verified.keys())}", flush=True)


if __name__ == "__main__":
    main()
