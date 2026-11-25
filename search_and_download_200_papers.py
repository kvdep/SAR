# -*- coding: utf-8 -*-
"""Поиск, загрузка и извлечение текста 200+ новых научных статей по тематике
радиолокационной фильтрации спекла и восстановления данных SAR из архива arXiv.
"""

import os
import sys
import time
import json
import re
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import fitz  # PyMuPDF

sys.stdout.reconfigure(encoding='utf-8')

PAPERS_DIR = r"D:\ПРОФ\ВУЗ\ВТСК\SAR\.pdf\статьи"
TEXT_DIR = os.path.join(PAPERS_DIR, "выжимки_текст")
os.makedirs(PAPERS_DIR, exist_ok=True)
os.makedirs(TEXT_DIR, exist_ok=True)

# 1. Сбор существующих идентификаторов и файлов
existing_files = [f for f in os.listdir(PAPERS_DIR) if f.lower().endswith('.pdf')]
existing_ids = set()
for f in existing_files:
    clean_id = f.split('_')[0].replace('.pdf', '')
    existing_ids.add(clean_id.split('v')[0])

print(f"Текущее количество PDF-файлов в папке: {len(existing_files)}")
print(f"Существующих уникальных arXiv ID: {len(existing_ids)}")

SEARCH_CONFIGS = [
    # (query, max_pages, page_size)
    ('all:"SAR despeckling"', 4, 100),
    ('all:"SAR speckle reduction"', 4, 100),
    ('all:"SAR denoising"', 3, 100),
    ('all:"synthetic aperture radar" AND all:"speckle"', 4, 100),
    ('all:"SAR restoration"', 3, 100),
    ('all:"PolSAR" AND (all:"filtering" OR all:"speckle" OR all:"despeckling")', 3, 100),
    ('all:"InSAR" AND (all:"phase denoising" OR all:"phase filtering")', 3, 100),
    ('all:"Sentinel-1" AND all:"speckle"', 3, 100),
    ('ti:SAR AND (ti:speckle OR ti:despeckling OR ti:filtering)', 2, 100),
    ('cat:eess.IV AND all:"SAR despeckling"', 2, 100),
    ('cat:cs.CV AND all:"SAR despeckling"', 2, 100),
    ('all:"deep learning" AND all:"SAR despeckling"', 3, 100),
    ('all:"self-supervised" AND all:"SAR" AND all:"speckle"', 2, 100),
    ('all:"radar speckle" AND (all:"filtering" OR all:"reduction")', 2, 100),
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
        print(f"  Ошибка запроса к arXiv ({query}, start={start}): {e}")
        return []

def sanitize_title(title):
    clean = re.sub(r'[\\/*?:"<>|]', '', title)
    return clean[:60].strip()

all_candidates = {}

print("\n=== ЭТАП 1: Поиск релевантных статей в arXiv API ===")
for q, num_pages, page_size in SEARCH_CONFIGS:
    print(f"\nПоиск: {q} (до {num_pages * page_size} статей)...")
    for page in range(num_pages):
        start_idx = page * page_size
        results = query_arxiv(q, start=start_idx, max_results=page_size)
        time.sleep(3.2)  # Соблюдение лимита API arXiv
        new_in_page = 0
        for r in results:
            raw_id = r['id'].split('v')[0]
            if raw_id not in existing_ids and raw_id not in all_candidates:
                # Фильтр релевантности: название или аннотация должны содержать SAR / radar / speckle / despeckling
                text_corpus = (r['title'] + " " + r['summary']).lower()
                is_relevant = (
                    ('sar' in text_corpus or 'radar' in text_corpus or 'synthetic aperture' in text_corpus) and
                    ('speckle' in text_corpus or 'despeckl' in text_corpus or 'denois' in text_corpus or 'filter' in text_corpus or 'restor' in text_corpus)
                )
                if is_relevant:
                    all_candidates[raw_id] = r
                    new_in_page += 1
        print(f"  Страница {page+1}/{num_pages}: получено {len(results)}, новых релевантных кандидатов: {new_in_page}. Всего накоплено: {len(all_candidates)}")
        if len(all_candidates) >= 240:
            break
    if len(all_candidates) >= 240:
        break

print(f"\nИтого отобрано новых уникальных статей-кандидатов: {len(all_candidates)}")

target_candidates = list(all_candidates.values())[:215]
print(f"Целевой объем загрузки: {len(target_candidates)} статей.")

# Сохранение списка метаданных кандидатов
meta_path = os.path.join(PAPERS_DIR, "papers_200_metadata.json")
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(target_candidates, f, ensure_ascii=False, indent=2)

print("\n=== ЭТАП 2: Загрузка PDF и автоматическое извлечение текста ===")
downloaded_count = 0
extracted_count = 0

for idx, item in enumerate(target_candidates, 1):
    raw_id = item['id'].replace('/', '_')
    clean_title = sanitize_title(item['title'])
    pdf_filename = f"{raw_id}_{clean_title}.pdf"
    pdf_filepath = os.path.join(PAPERS_DIR, pdf_filename)
    txt_filename = f"{raw_id}_{clean_title}.txt"
    txt_filepath = os.path.join(TEXT_DIR, txt_filename)

    # 1. Скачивание PDF при отсутствии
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
                downloaded_count += 1
                break
            except Exception as e:
                time.sleep(3)
        time.sleep(1.5)
        if not success:
            print(f"  [{idx}/{len(target_candidates)}] [ОШИБКА ЗАГРУЗКИ] {raw_id}")
            continue
    else:
        success = True

    # 2. Извлечение структурированного текста через PyMuPDF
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
            extracted_count += 1
        except Exception as e:
            print(f"  [{idx}/{len(target_candidates)}] [ОШИБКА ИЗВЛЕЧЕНИЯ ТЕКСТА] {raw_id}: {e}")

    if idx % 10 == 0 or idx == len(target_candidates):
        print(f"  Прогресс: {idx}/{len(target_candidates)} обработано (скачано новых: {downloaded_count}, извлечено текстов: {extracted_count}).")

print(f"\nЗагрузка и парсинг завершены!")
print(f"Всего новых скачанных PDF: {downloaded_count}")
print(f"Всего новых извлеченных текстов: {extracted_count}")
total_pdfs = len([f for f in os.listdir(PAPERS_DIR) if f.lower().endswith('.pdf')])
print(f"ИТОГО PDF-файлов в папке статей: {total_pdfs}")
