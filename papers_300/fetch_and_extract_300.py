# -*- coding: utf-8 -*-
"""Загружает >= 315 релевантных научных PDF-статей по двум потокам:
1. SAR despeckling / restoration / PolSAR / InSAR (arXiv + OpenAlex OA);
2. Общее расшумление изображений/сигналов с переносимыми на SAR идеями
   (self-supervised N2N/N2V/Neighbor2Neighbor/Blind2Unblind/Noise2Score/R2R,
   SURE, multiplicative/Gamma/Poisson, diffusion/flow-matching, WNNM/BM3D/VST/PnP,
   трансформеры/NAFNet/Restormer/MambaIR, ultrasound/OCT/sonar speckle).

Приоритизирует статьи с прямым упоминанием despeckling/denoising/speckle в заголовке
и отсекает ложные совпадения вроде Pipelined-SAR ADC.
"""

from __future__ import annotations

import hashlib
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
CANDIDATES_PATH = os.path.join(HERE, "candidates_cache.json")
MANIFEST_PATH = os.path.join(HERE, "corpus_manifest.json")
os.makedirs(PDF_DIR, exist_ok=True)
os.makedirs(TEXT_DIR, exist_ok=True)

TARGET_SAR = 190
TARGET_GENERAL = 125
TARGET_TOTAL = 315

# Дополнительные точечные запросы по заголовкам arXiv для 100% покрытия SAR-despeckling за 10 лет
EXTRA_ARXIV_QUERIES: List[Tuple[str, int, str, str]] = [
    ('sar_despeckling', 200, 'relevance', 'ti:"SAR" AND (ti:"despeckling" OR ti:"speckle" OR ti:"denoising")'),
    ('sar_despeckling', 150, 'submittedDate', 'ti:"despeckling" OR ti:"speckle reduction" OR ti:"speckle filtering"'),
]

ARXIV_QUERIES: List[Tuple[str, int, str, str]] = [
    ('sar_despeckling', 200, 'submittedDate', 'all:"SAR" AND (all:"despeckling" OR all:"speckle reduction" OR all:"speckle")'),
    ('sar_despeckling', 150, 'submittedDate', '(all:"PolSAR" OR all:"InSAR" OR all:"Sentinel-1") AND (all:"despeckling" OR all:"speckle" OR all:"phase denoising")'),
    ('general_denoising', 160, 'relevance', 'all:"image denoising" AND (all:"self-supervised" OR all:"Noise2Noise" OR all:"Noise2Void" OR all:"SURE" OR all:"NAFNet" OR all:"Restormer" OR all:"Mamba" OR all:"WNNM")'),
    ('general_denoising', 140, 'relevance', '(all:"multiplicative noise" OR all:"ultrasound" OR all:"Poisson denoising" OR all:"gamma noise") AND (all:"despeckling" OR all:"speckle" OR all:"denoising")'),
] + EXTRA_ARXIV_QUERIES

OPENALEX_QUERIES: List[Tuple[str, int, str]] = [
    ('sar_despeckling', 150, 'SAR image despeckling synthetic aperture radar'),
    ('sar_despeckling', 100, 'PolSAR speckle filtering Sentinel-1 despeckling'),
    ('sar_despeckling', 100, 'SAR despeckling deep learning diffusion transformer self-supervised'),
    ('general_denoising', 100, 'self-supervised image denoising Noise2Noise Noise2Void Blind2Unblind'),
    ('general_denoising', 100, 'multiplicative speckle noise removal ultrasound WNNM SURE diffusion denoising'),
]

EXCLUDE_PAT = re.compile(r"SAR ADC|successive approximation|specific absorption rate|pipelined[- ]SAR|dehazing|vessel detection|ship detection|aircraft target|heart mesh", re.I)
TITLE_DESPECKLE_PAT = re.compile(r"despeckl|speckle|denois|multiplicative|gamma noise|poisson|phase.?filter|noise2|blind.?spot|sure\b|stein|wnnm|bm3d|nafnet|restormer|swinir|uformer|mambair|recorrupt|tweedie|diffusion bridge|in.?sar.*filter|polsar.*filter|nonlocal shrinkage", re.I)
ABS_DESPECKLE_PAT = re.compile(r"despeckl|speckle reduction|speckle noise|multiplicative noise|denois|phase filtering|bm3d|wnnm|noise2noise|noise2void|blind-spot", re.I)


def _relevance_score(item: Dict) -> Tuple[int, int, str, int]:
    title = item.get("title", "")
    abstract = item.get("abstract", "")
    txt = f"{title} {abstract}"
    if EXCLUDE_PAT.search(txt):
        return (-1, 0, "", 0)
    t_hit = 2 if TITLE_DESPECKLE_PAT.search(title) else 0
    a_hit = 1 if ABS_DESPECKLE_PAT.search(abstract) else 0
    if t_hit == 0 and a_hit == 0:
        return (0, 0, "", 0)
    is_arxiv = 1 if "arxiv.org" in (item.get("pdf_url") or "") else 0
    return (t_hit + a_hit, is_arxiv, (item.get("published") or "")[:10], int(item.get("cited_by_count") or 0))


def _ssl_context() -> ssl.SSLContext:
    ca = os.environ.get("SSL_CERT_FILE")
    if ca and os.path.isfile(ca):
        return ssl.create_default_context(cafile=ca)
    return ssl.create_default_context()


def _http_get(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    ctx = _ssl_context()
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SAR-Research-Agent/1.2 (mailto:research@local)"},
            )
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (400, 401, 403, 404, 410, 451):
                raise RuntimeError(f"HTTP {exc.code} (no retry) for {url}") from exc
            wait = 20.0 * (attempt + 1) if exc.code == 429 else 2.0 * (attempt + 1)
            time.sleep(wait)
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def query_arxiv(stream: str, max_results: int, sort_by: str, query: str) -> List[Dict]:
    entries: List[Dict] = []
    batch = min(200, max_results)
    for start in range(0, max_results, batch):
        url = (
            "https://export.arxiv.org/api/query?"
            f"search_query={urllib.parse.quote(query)}"
            f"&start={start}&max_results={min(batch, max_results - start)}"
            f"&sortBy={sort_by}&sortOrder=descending"
        )
        try:
            xml_bytes = _http_get(url, timeout=45, retries=3)
        except Exception as err:
            print(f"  [WARN] arXiv query error ({stream}): {err}", flush=True)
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
                "paper_id": f"arxiv_{base_id.replace('/', '_')}",
                "source": "arxiv",
                "arxiv_id": raw_id,
                "base_id": base_id,
                "doi": "",
                "stream": stream,
                "query": query,
                "title": " ".join((title_node.text or "").split()),
                "abstract": " ".join(((sum_node.text if sum_node is not None else "") or "").split()),
                "published": (pub_node.text if pub_node is not None else "")[:10],
                "authors": authors[:8],
                "pdf_url": pdf_url,
            })
        time.sleep(3.5)
        if len(page_items) < batch:
            break
    return entries


def _invert_abstract(inv: Optional[Dict]) -> str:
    if not inv or not isinstance(inv, dict):
        return ""
    words: Dict[int, str] = {}
    for w, positions in inv.items():
        for p in positions:
            words[p] = w
    if not words:
        return ""
    return " ".join(words[k] for k in sorted(words))


def query_openalex(stream: str, target_count: int, search_text: str) -> List[Dict]:
    entries: List[Dict] = []
    per_page = 100
    max_pages = max(1, (target_count + per_page - 1) // per_page)
    for page in range(1, max_pages + 1):
        url = (
            "https://api.openalex.org/works?"
            f"search={urllib.parse.quote(search_text)}"
            "&filter=open_access.is_oa:true,publication_year:2015-2026"
            f"&per-page={per_page}&page={page}&sort=cited_by_count:desc"
        )
        try:
            raw = _http_get(url, timeout=30, retries=3)
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception as err:
            print(f"  [WARN] OpenAlex error ({search_text[:35]}): {err}", flush=True)
            break
        results = data.get("results") or []
        if not results:
            break
        for w in results:
            title = " ".join(((w.get("title") or "")).split())
            if not title:
                continue
            pdf_url = None
            arxiv_base = None
            doi = (w.get("doi") or "").replace("https://doi.org/", "")
            oa = w.get("best_oa_location") or {}
            if oa.get("pdf_url"):
                pdf_url = oa["pdf_url"]
            for loc in (w.get("locations") or []):
                lurl = loc.get("landing_page_url") or ""
                purl = loc.get("pdf_url") or ""
                if "arxiv.org/abs/" in lurl:
                    arxiv_base = lurl.split("arxiv.org/abs/")[-1].split("v")[0].strip()
                    if not pdf_url:
                        pdf_url = f"https://arxiv.org/pdf/{arxiv_base}.pdf"
                if not pdf_url and purl:
                    pdf_url = purl
            if not pdf_url:
                continue
            oa_id = (w.get("id") or "").split("/")[-1]
            paper_id = (
                f"arxiv_{arxiv_base.replace('/', '_')}"
                if arxiv_base
                else f"oa_{oa_id or hashlib.sha1(title.encode('utf-8')).hexdigest()[:10]}"
            )
            authors = []
            for a in (w.get("authorships") or [])[:8]:
                name = ((a.get("author") or {}).get("display_name") or "").strip()
                if name:
                    authors.append(name)
            entries.append({
                "paper_id": paper_id,
                "source": "openalex",
                "arxiv_id": arxiv_base or "",
                "base_id": arxiv_base or paper_id,
                "doi": doi,
                "stream": stream,
                "query": search_text,
                "title": title,
                "abstract": _invert_abstract(w.get("abstract_inverted_index")),
                "published": str(w.get("publication_date") or w.get("publication_year") or ""),
                "authors": authors,
                "pdf_url": pdf_url,
                "cited_by_count": w.get("cited_by_count", 0),
            })
        time.sleep(0.25)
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


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def main() -> None:
    print("=== Поиск метаданных: arXiv (вкл. title-запросы) + OpenAlex OA ===", flush=True)
    candidates: Dict[str, Dict] = {}
    seen_titles = set()

    if os.path.isfile(CANDIDATES_PATH):
        try:
            with open(CANDIDATES_PATH, encoding="utf-8") as f:
                cached = json.load(f)
            for c in cached:
                candidates[c["paper_id"]] = c
                seen_titles.add(_norm_title(c["title"]))
            print(f"Загружено из кэша кандидатов: {len(candidates)}", flush=True)
        except Exception:
            pass

    def _add_items(items: List[Dict], label: str) -> None:
        added = 0
        for item in items:
            pid = item["paper_id"]
            nt = _norm_title(item["title"])
            if not nt or pid in candidates or nt in seen_titles:
                continue
            candidates[pid] = item
            seen_titles.add(nt)
            added += 1
        print(f"  [{label}] +{added} (всего кандидатов={len(candidates)})", flush=True)

    # Добираем точечные title-запросы по arXiv, если кэш ещё без них
    existing_queries = {c.get("query", "") for c in candidates.values()}
    for stream, limit, sort_by, query in EXTRA_ARXIV_QUERIES:
        if query not in existing_queries:
            items = query_arxiv(stream, limit, sort_by, query)
            _add_items(items, f"arXiv-TI:{stream}")

    if len(candidates) < 420:
        for stream, limit, sort_by, query in ARXIV_QUERIES:
            if query not in existing_queries:
                _add_items(query_arxiv(stream, limit, sort_by, query), f"arXiv:{stream}")
        for stream, limit, search_text in OPENALEX_QUERIES:
            if search_text not in existing_queries:
                _add_items(query_openalex(stream, limit, search_text), f"OpenAlex:{stream}")

    with open(CANDIDATES_PATH, "w", encoding="utf-8") as f:
        json.dump(list(candidates.values()), f, ensure_ascii=False, indent=2)

    # Очищаем уже попавшие оффтопик-файлы (SAR ADC / dehazing / ATR и т.д.)
    manifest: List[Dict] = []
    if os.path.isfile(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, encoding="utf-8") as f:
                manifest = json.load(f)
        except Exception:
            manifest = []

    kept_manifest: List[Dict] = []
    for m in manifest:
        score = _relevance_score(m)
        if score[0] <= 0 or not os.path.isfile(m.get("text_path", "")):
            for p in (m.get("pdf_path", ""), m.get("text_path", "")):
                if p and os.path.isfile(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        else:
            kept_manifest.append(m)
    manifest = kept_manifest

    done_ids = {m["paper_id"] for m in manifest}
    sar_done = sum(1 for m in manifest if m["stream"] == "sar_despeckling")
    gen_done = sum(1 for m in manifest if m["stream"] == "general_denoising")
    print(f"После фильтра релевантности уже готово: SAR={sar_done}, General={gen_done}, Всего={len(done_ids)}", flush=True)

    sar_candidates = [v for v in candidates.values() if v["stream"] == "sar_despeckling" and _relevance_score(v)[0] > 0]
    gen_candidates = [v for v in candidates.values() if v["stream"] == "general_denoising" and _relevance_score(v)[0] > 0]
    sar_candidates.sort(key=_relevance_score, reverse=True)
    gen_candidates.sort(key=_relevance_score, reverse=True)
    print(f"Высокорелевантные кандидаты: SAR={len(sar_candidates)}, General={len(gen_candidates)}", flush=True)

    ordered: List[Dict] = []
    si, gi = 0, 0
    while si < len(sar_candidates) or gi < len(gen_candidates):
        for _ in range(2):
            if si < len(sar_candidates):
                ordered.append(sar_candidates[si])
                si += 1
        if gi < len(gen_candidates):
            ordered.append(gen_candidates[gi])
            gi += 1

    for item in ordered:
        if sar_done + gen_done >= TARGET_TOTAL:
            break
        if item["stream"] == "sar_despeckling" and sar_done >= TARGET_SAR and gen_done < TARGET_GENERAL:
            continue
        if item["stream"] == "general_denoising" and gen_done >= TARGET_GENERAL and sar_done < TARGET_SAR:
            continue

        pid = item["paper_id"]
        if pid in done_ids:
            continue
        pdf_path = os.path.join(PDF_DIR, f"{pid}.pdf")
        txt_path = os.path.join(TEXT_DIR, f"{pid}.txt")

        try:
            if not os.path.isfile(pdf_path) or os.path.getsize(pdf_path) < 12000:
                pdf_bytes = _http_get(item["pdf_url"], timeout=35, retries=2)
                if not pdf_bytes[:1024].lstrip().startswith(b"%PDF"):
                    raise ValueError("Not a valid PDF header")
                with open(pdf_path, "wb") as handle:
                    handle.write(pdf_bytes)
                time.sleep(0.25)

            pages, chars = extract_text_from_pdf(pdf_path, txt_path)
            rec = {
                **item,
                "pdf_path": pdf_path,
                "text_path": txt_path,
                "pages": pages,
                "chars": chars,
            }
            manifest.append(rec)
            done_ids.add(pid)
            if item["stream"] == "sar_despeckling":
                sar_done += 1
            else:
                gen_done += 1

            if len(done_ids) % 10 == 0:
                with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                print(
                    f"[PROGRESS] Релевантных PDF+текст: {len(done_ids)}/{TARGET_TOTAL} "
                    f"(SAR={sar_done}, GEN={gen_done}) | last={pid} ({pages}p, {chars}ch)",
                    flush=True,
                )
        except Exception as err:
            print(f"  [SKIP] {pid}: {err}", flush=True)
            if os.path.isfile(pdf_path):
                try:
                    os.remove(pdf_path)
                except OSError:
                    pass

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Всего релевантных PDF+текст: {len(done_ids)} (SAR={sar_done}, GEN={gen_done}). Манифест: {MANIFEST_PATH}", flush=True)


if __name__ == "__main__":
    main()
