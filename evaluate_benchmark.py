# -*- coding: utf-8 -*-
"""Валидация всех 49 методов фильтрации SAR на эталонном полигоне Benevento
со строгим temporal holdout (без утечки летней контрольной даты в стек).
"""

from __future__ import annotations

import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from run_full_multi_scene_eval import evaluate_scene


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Evaluating Benevento benchmark (all 49 filters, leakage-free temporal holdout)...")
    ben_res = evaluate_scene("benevento", n_runs=3)
    print(f"\nCompleted Benevento. Total filters evaluated: {len(ben_res)}")
    out_path = os.path.join(BASE_DIR, "benevento_eval_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(ben_res, f, ensure_ascii=False, indent=2)
