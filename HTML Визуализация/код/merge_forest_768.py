# -*- coding: utf-8 -*-
"""Подмена территории 'forest' в живом html/data.js на версию 768px из html_768_f/data.js.
Остальные территории и FILTER_METADATA остаются без изменений (их догонит полная пересборка).
"""

import json
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
LIVE = os.path.join(BASE, "..", "html", "data.js")
FOREST = os.path.join(BASE, "..", "html_768_f", "data.js")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MARK = "window.DATA = "


def load_bundle(path):
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    i1 = content.find(MARK)
    i2 = content.find(";\nwindow.FILTER_METADATA")
    data = json.loads(content[i1 + len(MARK):i2].strip())
    meta_i = content.find("window.FILTER_METADATA = ")
    meta = json.loads(content[meta_i + len("window.FILTER_METADATA = "):].strip().rstrip(";\n"))
    return data, meta


print("[1/3] Загрузка живого бандла (131 МБ)...")
live_data, live_meta = load_bundle(LIVE)
print("      сцен:", len([k for k in live_data if not k.startswith('_')]))

print("[2/3] Загрузка леса 768px...")
f_data, f_meta = load_bundle(FOREST)
if "forest" not in f_data:
    print("[ОШИБКА] В html_768_f/data.js нет территории forest!")
    sys.exit(1)
f_entry = f_data["forest"]
seasons = f_entry.get("seasons", {})
for tk, pipes in seasons.items():
    n = len([x for x in pipes if not x.startswith('_')])
    print(f"      forest/{tk}: {n} методов")
if len(seasons) != 4:
    print("[ОШИБКА] Сезонов не 4 — сборка неполная!")
    sys.exit(1)

print("[3/3] Подмена и запись...")
live_data["forest"] = f_entry
with open(LIVE, "w", encoding="utf-8") as f:
    f.write(MARK + json.dumps(live_data) + ";\n")
    f.write("window.FILTER_METADATA = " + json.dumps(live_meta, ensure_ascii=False) + ";\n")

sz = os.path.getsize(LIVE)
print(f"[ГОТОВО] data.js обновлен: {sz / 1024 / 1024:.1f} МБ, лес теперь в 768px q75.")
