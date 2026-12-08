# -*- coding: utf-8 -*-
"""Загружает >= 300 научных PDF-статей по двум потокам:
1. SAR despeckling / restoration / PolSAR / InSAR (arXiv, особенно 2016–2026 + базовые работы);
2. Общее расшумление изображений/сигналов с переносимыми на SAR идеями
   (self-supervised N2N/N2V/Neighbor2Neighbor/Blind2Unblind, SURE, multiplicative/Gamma/Poisson,
   diffusion/flow-matching, WNNM/BM3D/VST/PnP, трансформеры/NAFNet/MambaIR, ultrasound speckle).

Извлекает полный текст через pdftotext (Poppler) с резервом pypdf и строит corpus_manifest.json.
"""

from __future__ import annotations

import json
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
PDF_DIR = os.path.join(HERE, "pdfs")
TEXT_DIR = os.path.join(HERE, "texts")
MANIFEST_PATH = os.path.join(HERE, "corpus_manifest.json")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(TEXT_DIR, exist_ok=True)

TARGET_SAR = 185
TARGET_GENERAL = 125
TARGET_TOTAL = 310

SAR_QUERIES: List[Tuple[str, int, str]] = [
    ('all:"SAR despeckling"', 120, "submittedDate"),
    ('all:"SAR speckle reduction"', 100, "submittedDate"),
    ('all:"synthetic aperture radar" AND (all:"despeckling" OR all:"speckle reduction")', 120, "submittedDate"),
    ('all:"SAR denoising" OR all:"SAR restoration"', 100, "submittedDate"),
    ('all:"PolSAR" AND (all:"despeckling" OR all:"speckle" OR all:"filtering")', 80, "submittedDate"),
    ('all:"InSAR" AND (all:"phase denoising" OR all:"phase filtering" OR all:"phase restoration")', 80, "submittedDate"),
    ('all:"Sentinel-1" AND (all:"speckle" OR all:"despeckling")', 80, "submittedDate"),
    ('(all:"SAR" OR all:"radar") AND (all:"self-supervised" OR all:"blind-spot" OR all:"Noise2Void" OR all:"Noise2Noise") AND all:"speckle"', 60, "relevance"),
    ('all:"SAR" AND (all:"diffusion" OR all:"transformer" OR all:"Mamba" OR all:"Swin") AND (all:"despeckling" OR all:"speckle" OR all:"denoising")', 80, "submittedDate"),
]

GENERAL_QUERIES: List[Tuple[str, int, str]] = [
    ('ti:Noise2Noise OR ti:Noise2Void OR ti:Noise2Self OR ti:Neighbor2Neighbor OR ti:Blind2Unblind OR ti:Self2Self OR ti:Noise2Score', 50, "relevance"),
    ('all:"self-supervised" AND all:"image denoising"', 80, "submittedDate"),
    ('all:"image denoising" AND (all:"SURE" OR all:"Stein" OR all:"equivariant imaging")', 60, "relevance"),
    ('ti:NAFNet OR ti:Restormer OR ti:SwinIR OR ti:Uformer OR ti:MambaIR OR ti:SCUNet OR ti:DnCNN OR ti:FFDNet', 40, "relevance"),
    ('all:"multiplicative noise" AND (all:"denoising" OR all:"restoration" OR all:"removal" OR all:"speckle")', 80, "relevance"),
    ('all:"ultrasound" AND (all:"speckle reduction" OR all:"despeckling")', 70, "submittedDate"),
    ('all:"Poisson denoising" OR (all:"variance stabilizing" AND all:"denoising")', 60, "relevance"),
    ('(all:"weighted nuclear norm" OR all:"WNNM" OR all:"BM3D" OR all:"non-local") AND all:"image denoising"', 70, "relevance"),
    ('all:"image denoising" AND (all:"diffusion model" OR all:"flow matching" OR all:"plug-and-play")', 70, "submittedDate"),
    ('all:"gamma noise" AND (all:"denoising" OR all:"restoration")', 50, "relevance"),
    ('all:"denoising" AND (all:"wavelet" OR all:"shearlet" OR all:"curvelet" OR all:"Total Variation" OR all:"ADMM") AND all:"image"', 70, "relevance"),
]


def _ssl_context() -> ssl.SSLContext:
    ca = os.environ.get("SSL_CERT_FILE")
    if ca and os.path.isfile(ca):
        return ssl.create_default_context(cafile=ca)
    return ssl.create_default_context()


def _http_get(url: str, timeout: int = 35, retries: int = 3) -> bytes:
    ctx = _ssl_context()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SAR-Research-Agent/1.0 (mailto:research@local)"},
            )
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def query_arxiv(query: str, max_results: int, sort_by: str, stream: str) -> List[Dict]:
    entries: List[Dict] = []
    batch = min(100, max_results)
    for start in range(0, max_results, batch):
        url = (
            "https://export.arxiv.org/api/query?"
            f"search_query={urllib.parse.quote(query)}"
            f"&start={start}&max_results={min(batch, max_results - start)}"
            f"&sortBy={sort_by}&sortOrder=descending"
        )
        try:
            xml_bytes = _http_get(url, timeout=35, retries=3)
        except Exception as err:
            print(f"  [WARN] arXiv query error ({query}): {err}", flush=True)
            break
        root = ET.fromstring(xml_bytes)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        page_items = root.findall("atom:entry", ns)
        if not page_items:
            break
        for entry in page_items:
            id_node = entry.find("atom:id", ns)
            title_node = entry.find("atom:title", ns)
            sum_node = entry.find("atom:summary", ns)
            pub_node = entry.find("atom:published", ns)
            if id_node is None or title_node is None:
                continue
            raw_id = id_node.text.split("/abs/")[-1].strip()
            base_id = raw_id.split("v")[0]
            pdf_url = f"https://arxiv.org/pdf/{raw_id}.pdf"
            for link in entry.findall("atom:link", ns):
                if link.attrib.get("title") == "pdf" or link.attrib.get("type") == "application/pdf":
                    pdf_url = link.attrib.get("href", pdf_url)
                    break
            authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns) if a.find("atom:name", ns) is not None]
            entries.append({
                "arxiv_id": raw_id,
                "base_id": base_id,
                "stream": stream,
                "query": query,
                "title": " ".join((title_node.text or "").split()),
                "abstract": " ".join(((sum_node.text if sum_node is not None else "") or "").split()),
                "published": (pub_node.text if pub_node is not None else "")[:10],
                "authors": authors[:8],
                "pdf_url": pdf_url,
            })
        time.sleep(3.1)
        if len(page_items) < batch:
            break
    return entries


def extract_text_from_pdf(pdf_path: str, txt_path: str) -> Tuple[int, int]:
    """Извлекает текст через pdftotext с фоллбэком на pypdf."""
    reader = PdfReader(pdf_path)
    pages = len(reader.pages)
    if pages < 2:
        raise ValueError(f"Too few pages ({pages})")

    text = ""
    try:
        res = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", pdf_path, "-"],
            capture_output=True,
            timeout=30,
        )
        if res.returncode == 0 and res.stdout:
            text = res.stdout.decode("utf-8", errors="replace")
    except Exception:
        text = ""

    if len(text.strip()) < 1500:
        chunks = []
        for idx, page in enumerate(reader.pages, 1):
            chunks.append(f"\n--- Page {idx} ---\n" + (page.extract_text() or ""))
        text = "\n".join(chunks)

    text = re.sub(r"\r\n?", "\n", text)
    if len(text.strip()) < 1500:
        raise ValueError(f"Extracted text too short ({len(text.strip())} chars)")

    with open(txt_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return pages, len(text)


def main() -> None:
    print("=== Поиск метаданных arXiv для SAR и General Denoising ===", flush=True)
    candidates: Dict[str, Dict] = {}

    for query, limit, sort_by in SAR_QUERIES:
        items = query_arxiv(query, limit, sort_by, "sar_despeckling")
        added = 0
        for item in items:
            bid = item["base_id"]
            if bid not in candidates:
                candidates[bid] = item
                added += 1
        print(f"  [SAR] +{added} (total candidates={len(candidates)}): {query[:55]}", flush=True)

    sar_candidates = [v for v in candidates.values() if v["stream"] == "sar_despeckling"]
    for query, limit, sort_by in GENERAL_QUERIES:
        items = query_arxiv(query, limit, sort_by, "general_denoising")
        added = 0
        for item in items:
            bid = item["base_id"]
            if bid not in candidates:
                candidates[bid] = item
                added += 1
        print(f"  [GEN] +{added} (total candidates={len(candidates)}): {query[:55]}", flush=True)

    gen_candidates = [v for v in candidates.values() if v["stream"] == "general_denoising"]
    # Приоритет: последние 10 лет (2016–2026) + ранние фундаментальные работы в выборке
    sar_candidates.sort(key=lambda x: x["published"], reverse=True)
    gen_candidates.sort(key=lambda x: x["published"], reverse=True)
    print(f"\nКандидаты: SAR={len(sar_candidates)}, General={len(gen_candidates)}", flush=True)

    ordered: List[Dict] = []
    # Чередуем/отбираем нужное количество по обоим потокам
    ordered.extend(sar_candidates[:TARGET_SAR + 60])
    ordered.extend(gen_candidates[:TARGET_GENERAL + 60])

    manifest: List[Dict] = []
    if os.path.isfile(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = []
    done_ids = {m["base_id"] for m in manifest if os.path.isfile(m.get("text_path", ""))}
    sar_done = sum(1 for m in manifest if m["base_id"] in done_ids and m["stream"] == "sar_despeckling")
    gen_done = sum(1 for m in manifest if m["base_id"] in done_ids and m["stream"] == "general_denoising")
    print(f"Уже готово: SAR={sar_done}, General={gen_done}, Всего={len(done_ids)}", flush=True)

    for item in ordered:
        total_done = sar_done + gen_done
        if total_done >= TARGET_TOTAL:
            break
        if item["stream"] == "sar_despeckling" and sar_done >= TARGET_SAR and gen_done < TARGET_GENERAL:
            continue
        if item["stream"] == "general_denoising" and gen_done >= TARGET_GENERAL and sar_done < TARGET_SAR:
            continue

        bid = item["base_id"]
        if bid in done_ids:
            continue
        safe_id = bid.replace("/", "_")
        pdf_path = os.path.join(PDF_DIR, f"{safe_id}.pdf")
        txt_path = os.path.join(TEXT_DIR, f"{safe_id}.txt")

        try:
            if not os.path.isfile(pdf_path) or os.path.getsize(pdf_path) < 10000:
                pdf_bytes = _http_get(item["pdf_url"], timeout=45, retries=3)
                if not pdf_bytes.startswith(b"%PDF"):
                    raise ValueError("Not a valid PDF header")
                with open(pdf_path, "wb") as handle:
                    handle.write(pdf_bytes)
                time.sleep(0.6)

            pages, chars = extract_text_from_pdf(pdf_path, txt_path)
            rec = {
                **item,
                "pdf_path": pdf_path,
                "text_path": txt_path,
                "pages": pages,
                "chars": chars,
            }
            manifest.append(rec)
            done_ids.add(bid)
            if item["stream"] == "sar_despeckling":
                sar_done += 1
            else:
                gen_done += 1

            if len(done_ids) % 10 == 0:
                with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                print(
                    f"[PROGRESS] Скачано и извлечено: {len(done_ids)}/{TARGET_TOTAL} "
                    f"(SAR={sar_done}, GEN={gen_done}) | last={safe_id} ({pages}p, {chars}ch)",
                    flush=True,
                )
        except Exception as err:
            print(f"  [SKIP] {safe_id}: {err}", flush=True)
            if os.path.isfile(pdf_path):
                try:
                    os.remove(pdf_path)
                except OSError:
                    pass

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Всего PDF+текст: {len(done_ids)} (SAR={sar_done}, GEN={gen_done}). Манифест: {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
