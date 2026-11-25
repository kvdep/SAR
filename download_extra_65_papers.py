# -*- coding: utf-8 -*-
"""Догрузка дополнительных 65+ научных статей по тематике фильтрации и обработки данных SAR
для гарантированного превышения отметки 200+ новых публикаций (итого свыше 270 статей).
"""

import os
import sys
import time
import json
import re
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import fitz

sys.stdout.reconfigure(encoding='utf-8')

PAPERS_DIR = r"D:\ПРОФ\ВУЗ\ВТСК\SAR\.pdf\статьи"
TEXT_DIR = os.path.join(PAPERS_DIR, "выжимки_текст")

existing_files = [f for f in os.listdir(PAPERS_DIR) if f.lower().endswith('.pdf')]
existing_ids = set()
for f in existing_files:
    clean_id = f.split('_')[0].replace('.pdf', '')
    existing_ids.add(clean_id.split('v')[0])

print(f"Текущее количество PDF в папке: {len(existing_files)}")
print(f"Существующих arXiv ID: {len(existing_ids)}")

ADDITIONAL_QUERIES = [
    ('all:"synthetic aperture radar" AND (all:"denoising" OR all:"filtering")', 4, 100),
    ('all:"radar" AND all:"speckle" AND (all:"filter" OR all:"reduction" OR all:"denoising")', 3, 100),
    ('all:"polarimetric synthetic aperture radar" AND (all:"filtering" OR all:"speckle")', 3, 100),
    ('all:"InSAR" AND (all:"filtering" OR all:"denoising" OR all:"interferogram")', 3, 100),
    ('all:"SAR" AND (all:"super-resolution" OR all:"reconstruction") AND all:"speckle"', 3, 100),
    ('all:"SAR" AND all:"wavelet" AND all:"speckle"', 3, 100),
    ('all:"SAR" AND all:"total variation" AND all:"speckle"', 3, 100),
    ('all:"Sentinel-1" AND all:"filtering"', 3, 100),
    ('all:"SAR" AND all:"BM3D"', 2, 100),
    ('all:"SAR" AND all:"diffusion" AND all:"speckle"', 2, 100),
]

def query_arxiv(query, start=0, max_results=100):
    encoded_q = urllib.parse.quote(query)
    url = f"http://export.arxiv.org/api/query?search_query={encoded_q}&start={start}&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req, timeout=35) as resp:
            content = resp.read()
        root = ET.fromstring(content)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        entries = []
        for entry in root.findall('atom:entry', ns):
            id_val = entry.find('atom:id', ns).text.split('/abs/')[-1]
            title = " ".join(entry.find('atom:title', ns).text.split())
            summary = " ".join(entry.find('atom:summary', ns).text.split())
            published = entry.find('atom:published', ns).text
            pdf_link = None
            for link in entry.findall('atom:link', ns):
                if link.attrib.get('title') == 'pdf' or link.attrib.get('type') == 'application/pdf':
                    pdf_link = link.attrib.get('href')
                    break
            if not pdf_link:
                pdf_link = f"https://arxiv.org/pdf/{id_val}.pdf"
            authors = [a.find('atom:name', ns).text for a in entry.findall('atom:author', ns) if a.find('atom:name', ns) is not None]
            entries.append({
                'id': id_val,
                'title': title,
                'summary': summary,
                'published': published,
                'pdf_url': pdf_link,
                'authors': authors
            })
        return entries
    except Exception as e:
        print(f"  Ошибка запроса ({query}, start={start}): {e}")
        return []

def sanitize_title(title):
    clean = re.sub(r'[\\/*?:"<>|]', '', title)
    return clean[:60].strip()

new_candidates = {}

print("\n=== Поиск дополнительных статей ===")
for q, num_pages, page_size in ADDITIONAL_QUERIES:
    print(f"\nПоиск: {q}...")
    for page in range(num_pages):
        start_idx = page * page_size
        results = query_arxiv(q, start=start_idx, max_results=page_size)
        time.sleep(3.2)
        added_in_page = 0
        for r in results:
            raw_id = r['id'].split('v')[0]
            if raw_id not in existing_ids and raw_id not in new_candidates:
                text_corpus = (r['title'] + " " + r['summary']).lower()
                is_rel = (
                    ('sar' in text_corpus or 'radar' in text_corpus or 'insar' in text_corpus or 'polsar' in text_corpus) and
                    ('speckle' in text_corpus or 'filter' in text_corpus or 'denois' in text_corpus or 'restor' in text_corpus or 'recon' in text_corpus)
                )
                if is_rel:
                    new_candidates[raw_id] = r
                    added_in_page += 1
        print(f"  Страница {page+1}/{num_pages}: +{added_in_page} релевантных. Всего новых: {len(new_candidates)}")
        if len(new_candidates) >= 80:
            break
    if len(new_candidates) >= 80:
        break

target_batch = list(new_candidates.values())[:75]
print(f"\nОтобрано к загрузке: {len(target_batch)} новых статей.")

downloaded = 0
extracted = 0

for idx, item in enumerate(target_batch, 1):
    raw_id = item['id'].replace('/', '_')
    clean_title = sanitize_title(item['title'])
    pdf_filename = f"{raw_id}_{clean_title}.pdf"
    pdf_filepath = os.path.join(PAPERS_DIR, pdf_filename)
    txt_filename = f"{raw_id}_{clean_title}.txt"
    txt_filepath = os.path.join(TEXT_DIR, txt_filename)

    if not os.path.exists(pdf_filepath):
        pdf_url = item['pdf_url']
        if not pdf_url.endswith('.pdf'):
            pdf_url = pdf_url + '.pdf'
        success = False
        for attempt in range(3):
            try:
                req = urllib.request.Request(pdf_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                with urllib.request.urlopen(req, timeout=45) as resp, open(pdf_filepath, 'wb') as out_f:
                    out_f.write(resp.read())
                success = True
                downloaded += 1
                break
            except Exception as e:
                time.sleep(3)
        time.sleep(1.5)
        if not success:
            print(f"  [{idx}/{len(target_batch)}] Ошибка загрузки {raw_id}")
            continue

    if os.path.exists(pdf_filepath) and not os.path.exists(txt_filepath):
        try:
            doc = fitz.open(pdf_filepath)
            full_text = []
            full_text.append(f"METADATA_ARXIV_ID: {item['id']}")
            full_text.append(f"TITLE: {item['title']}")
            full_text.append(f"AUTHORS: {', '.join(item['authors'])}")
            full_text.append(f"PUBLISHED: {item['published']}")
            full_text.append(f"ABSTRACT:\n{item['summary']}\n")
            full_text.append("="*80 + "\nFULL_TEXT:\n")
            for page_num in range(len(doc)):
                page = doc[page_num]
                full_text.append(f"\n--- PAGE {page_num + 1} ---\n")
                full_text.append(page.get_text())
            doc.close()
            with open(txt_filepath, 'w', encoding='utf-8') as tf:
                tf.write("\n".join(full_text))
            extracted += 1
        except Exception as e:
            print(f"  [{idx}/{len(target_batch)}] Ошибка парсинга {raw_id}: {e}")

    if idx % 10 == 0 or idx == len(target_batch):
        print(f"  Прогресс: {idx}/{len(target_batch)} (скачано: {downloaded}, извлечено: {extracted})")

total_final = len([f for f in os.listdir(PAPERS_DIR) if f.lower().endswith('.pdf')])
print(f"\nВсего дополнительных скачано: {downloaded}, извлечено: {extracted}")
print(f"ИТОГО ВСЕГО PDF В ПАПКЕ: {total_final}")
