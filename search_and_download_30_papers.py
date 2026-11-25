# -*- coding: utf-8 -*-
"""Поиск и скачивание не менее 30 новых научных статей по тематике
фильтрации и обесшумливания данных SAR (Synthetic Aperture Radar) из arXiv.
"""

import os
import sys
import time
import json
import urllib.request
import xml.etree.ElementTree as ET

PAPERS_DIR = r"D:\ПРОФ\ВУЗ\ВТСК\SAR\.pdf\статьи"
os.makedirs(PAPERS_DIR, exist_ok=True)

# Список существующих файлов
existing_files = os.listdir(PAPERS_DIR)
existing_ids = set()
for f in existing_files:
    # Извлечение префикса идентификатора arXiv если присутствует
    parts = f.split('_')
    if parts:
        clean_id = parts[0].replace('.pdf', '')
        existing_ids.add(clean_id)

print(f"Уже имеется файлов в папке: {len(existing_files)}, уникальных id: {len(existing_ids)}")

QUERIES = [
    'ti:SAR AND (ti:despeckling OR ti:speckle OR ti:restoration OR ti:denoising)',
    'all:"SAR despeckling"',
    'all:"synthetic aperture radar" AND (ti:speckle OR ti:despeckling)',
    'all:"SAR" AND all:"speckle reduction" AND (all:"deep learning" OR all:"wavelet" OR all:"nonlocal")',
    'all:"SAR image despeckling" OR all:"SAR image denoising"',
    'all:"multitemporal SAR" AND all:"speckle"',
    'all:"Sentinel-1" AND all:"despeckling"',
    'all:"SAR-BM3D" OR all:"PPB" OR all:"nonlocal SAR"',
    'ti:PolSAR AND (ti:filtering OR ti:speckle OR ti:despeckling)',
]

def search_arxiv(query, max_results=25):
    encoded_q = urllib.parse.quote(query)
    url = f"http://export.arxiv.org/api/query?search_query={encoded_q}&start=0&max_results={max_results}&sortBy=relevance&sortOrder=descending"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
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
        print(f"Ошибка поиска для '{query}': {e}")
        return []

all_found = {}
for q in QUERIES:
    print(f"Поиск по запросу: {q}...")
    results = search_arxiv(q, max_results=20)
    time.sleep(3)  # соблюдение лимита arXiv API
    for r in results:
        raw_id = r['id'].split('v')[0]
        if raw_id not in all_found:
            all_found[raw_id] = r
    print(f"  Найдено уникальных статей: {len(all_found)}")
    if len(all_found) >= 50:
        break

# Фильтрация тех, которые уже скачаны
candidates = []
for raw_id, r in all_found.items():
    already = False
    for ex in existing_ids:
        if raw_id in ex or ex in raw_id:
            already = True
            break
    if not already:
        candidates.append(r)

print(f"\nНовых кандидатов для скачивания: {len(candidates)}")

# Скачивание как минимум 30 статей
downloaded_papers = []
target_count = 32

for idx, p in enumerate(candidates, 1):
    if len(downloaded_papers) >= target_count:
        break

    safe_title = "".join(c for c in p['title'] if c.isalnum() or c in " _-")[:60].strip()
    clean_id = p['id'].replace('/', '_')
    filename = f"{clean_id}_{safe_title}.pdf"
    out_path = os.path.join(PAPERS_DIR, filename)

    print(f"[{len(downloaded_papers)+1}/{target_count}] Скачивание: {clean_id} - {p['title'][:65]}...")
    try:
        pdf_url = p['pdf_url']
        if not pdf_url.endswith('.pdf'):
            pdf_url += '.pdf'
        req = urllib.request.Request(pdf_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
        
        # Проверка что это валидный PDF (начинается с %PDF)
        if data.startswith(b'%PDF'):
            with open(out_path, 'wb') as f:
                f.write(data)
            p['local_path'] = out_path
            p['local_filename'] = filename
            downloaded_papers.append(p)
            print(f"  Успешно скачан ({len(data)} байт): {filename}")
        else:
            print(f"  Предупреждение: полученные данные не являются PDF ({data[:50]}), пропуск.")
    except Exception as e:
        print(f"  Ошибка скачивания {clean_id}: {e}")

    time.sleep(3)  # Rate limit

print(f"\nИтого успешно скачано новых статей: {len(downloaded_papers)}")

# Сохранение метаданных скачанных статей в JSON
meta_path = os.path.join(PAPERS_DIR, "new_downloaded_papers_metadata.json")
with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(downloaded_papers, f, ensure_ascii=False, indent=2)

print(f"Метаданные сохранены в: {meta_path}")
