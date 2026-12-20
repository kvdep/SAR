# -*- coding: utf-8 -*-
"""Собирает отдельный HTML-визуализатор `index_timeless.html` со ВСЕМИ данными (8 полигонов x 4 сезона)
и ВСЕМИ функциями UI (включая переключатель сезонов), но БЕЗ каких-либо многовременных методов:
- удалены `quegan_yu`, `tau_v`, `cascade_tau_v_p`, `cascade_tau_v_mulog`, `cascade_tau_v_srad`,
  `rabasar_dl`, `multitemp_gt` и любые `rabasar_*`;
- очищены `window.DATA`, `window.FILTER_METADATA`, `window.ABLATION_BEST`, `_benchmarks` и
  встроенные фоллбэки `_INLINE_FILTER_META` / `_INLINE_ABLATION_BEST` в HTML.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import build_full_benchmark as bfb
from config import HTML_DIR


MULTITEMP_IDS = frozenset({
    "quegan_yu",
    "tau_v",
    "cascade_tau_v_p",
    "cascade_tau_v_mulog",
    "cascade_tau_v_srad",
    "rabasar_dl",
    "multitemp_gt",
})


def _is_multitemp(fid: str) -> bool:
    return (fid in MULTITEMP_IDS) or fid.startswith("rabasar_")


def _extract_js_obj(raw: str, marker: str) -> Any:
    idx = raw.find(marker)
    if idx == -1:
        return []
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(raw, idx + len(marker))
    return obj


def _read_tail_utf8(path: str, max_bytes: int = 800_000) -> str:
    """Безопасно читает хвост большого файла без разрезания многобайтовых UTF-8 символов."""
    fsize = os.path.getsize(path)
    with open(path, "rb") as f:
        if fsize > max_bytes:
            f.seek(fsize - max_bytes)
        raw_bytes = f.read()
    return raw_bytes.decode("utf-8", errors="ignore")


def build_timeless_html() -> None:
    data_js_path = os.path.join(HTML_DIR, "data.js")
    index_html_path = os.path.join(HTML_DIR, "index.html")
    out_html_path = os.path.join(HTML_DIR, "index_timeless.html")
    out_js_1 = os.path.join(HTML_DIR, "data_timeless.js")
    out_js_2 = os.path.join(HTML_DIR, "data_timeless_part2.js")
    out_js_3 = os.path.join(HTML_DIR, "data_timeless_part3.js")

    print(f"[TIMELESS] Чтение полного бандла из {HTML_DIR}...", flush=True)
    app_data = bfb._load_existing_bundle(data_js_path)

    tail = _read_tail_utf8(data_js_path)
    raw_meta = _extract_js_obj(tail, "window.FILTER_METADATA = ")
    raw_ab = _extract_js_obj(tail, "window.ABLATION_BEST = ")

    clean_meta = [m for m in raw_meta if not _is_multitemp(str(m.get("id", "")))]
    if isinstance(raw_ab, dict) and isinstance(raw_ab.get("methods"), list):
        clean_methods = [m for m in raw_ab["methods"] if not _is_multitemp(str(m.get("filter_id", "")))]
        clean_ab = dict(raw_ab)
        clean_ab["methods"] = clean_methods
        clean_ab["count"] = len(clean_methods)
    else:
        clean_ab = raw_ab

    timeless_data: Dict[str, Any] = {}
    scene_keys = []
    for k, v in app_data.items():
        if str(k).startswith("_") or not isinstance(v, dict):
            if k in ("_benchmarks", "_paper_benchmarks") and isinstance(v, list):
                cleaned_bench = []
                for b in v:
                    b_copy = dict(b)
                    if isinstance(b_copy.get("pairs"), dict):
                        b_copy["pairs"] = {pk: pv for pk, pv in b_copy["pairs"].items() if not _is_multitemp(pk)}
                    cleaned_bench.append(b_copy)
                timeless_data[k] = cleaned_bench
            else:
                timeless_data[k] = v
            continue

        scene_keys.append(k)
        sc_copy = {kk: vv for kk, vv in v.items() if kk not in ("seasons", "pipelines")}
        clean_seasons = {}
        for s_name, pipes in v.get("seasons", {}).items():
            clean_seasons[s_name] = {pk: pv for pk, pv in pipes.items() if not _is_multitemp(pk)}
        sc_copy["seasons"] = clean_seasons
        timeless_data[k] = sc_copy

    n1 = max(1, len(scene_keys) // 3)
    n2 = max(n1 + 1, (2 * len(scene_keys)) // 3)
    part1: Dict[str, Any] = {k: v for k, v in timeless_data.items() if str(k).startswith("_")}
    part2: Dict[str, Any] = {}
    part3: Dict[str, Any] = {}
    for k in scene_keys[:n1]:
        part1[k] = timeless_data[k]
    for k in scene_keys[n1:n2]:
        part2[k] = timeless_data[k]
    for k in scene_keys[n2:]:
        part3[k] = timeless_data[k]

    bfb._atomic_write_text(
        out_js_1,
        "window.DATA = " + json.dumps(part1) + ";\n"
        + "window.FILTER_METADATA = " + bfb._safe_json_for_html(clean_meta) + ";\n"
        + "window.ABLATION_BEST = " + bfb._safe_json_for_html(clean_ab) + ";\n",
    )
    bfb._atomic_write_text(
        out_js_2,
        "Object.assign(window.DATA, " + json.dumps(part2) + ");\n",
    )
    bfb._atomic_write_text(
        out_js_3,
        "Object.assign(window.DATA, " + json.dumps(part3) + ");\n"
        + "for (const _k of Object.keys(window.DATA)) { if (!_k.startsWith('_') && window.DATA[_k].seasons && window.DATA[_k].seasons.spring) { window.DATA[_k].pipelines = window.DATA[_k].seasons.spring; } }\n",
    )

    with open(index_html_path, "r", encoding="utf-8") as f:
        html = f.read()

    old_scripts = (
        '    <script src="data.js"></script>\n'
        '    <script src="data_part2.js"></script>\n'
        '    <script src="data_part3.js"></script>\n'
        '    <script src="data_part4.js"></script>\n'
        '    <script src="data_part5.js"></script>'
    )
    old_scripts_crlf = old_scripts.replace("\n", "\r\n")
    new_scripts = (
        '    <script src="data_timeless.js"></script>\n'
        '    <script src="data_timeless_part2.js"></script>\n'
        '    <script src="data_timeless_part3.js"></script>'
    )
    if old_scripts_crlf in html:
        html = html.replace(old_scripts_crlf, new_scripts)
    elif old_scripts in html:
        html = html.replace(old_scripts, new_scripts)
    else:
        raise RuntimeError("Не найден блок подключения data*.js в index.html")

    html = html.replace("<title>", "<title>[Timeless] ", 1)
    # Гарантируем, что inline-фоллбэки в index_timeless.html берут очищенные window.FILTER_METADATA и window.ABLATION_BEST
    html = html.replace(
        "const _INLINE_FILTER_META = ",
        "const _INLINE_FILTER_META = window.FILTER_METADATA || ",
        1,
    )
    html = html.replace(
        "const _INLINE_ABLATION_BEST = ",
        "const _INLINE_ABLATION_BEST = window.ABLATION_BEST || ",
        1,
    )

    bfb._atomic_write_text(out_html_path, html)

    for p in (out_js_1, out_js_2, out_js_3, out_html_path):
        mb = os.path.getsize(p) / (1024.0 * 1024.0)
        print(f"  [TIMELESS] {os.path.basename(p)}: {mb:.1f} MiB", flush=True)
    print(f"[OK] {out_html_path}: {len(scene_keys)} полигонов x 4 сезона, {len(clean_meta)} односнимочных фильтров, 0 multitemp.", flush=True)


if __name__ == "__main__":
    build_timeless_html()
