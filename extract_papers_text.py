# -*- coding: utf-8 -*-
"""Модуль извлечения структурированного текста из скачанных научных PDF-статей
с использованием PyMuPDF (fitz) для анализа и выжимок субагентами.
"""

import os
import sys
import json
import re
import fitz  # PyMuPDF

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

PAPERS_DIR = r"D:\ПРОФ\ВУЗ\ВТСК\SAR\.pdf\статьи"
EXTRACTED_DIR = os.path.join(PAPERS_DIR, "выжимки_текст")
os.makedirs(EXTRACTED_DIR, exist_ok=True)

def extract_pdf_to_markdown(pdf_path, out_md_path):
    doc = fitz.open(pdf_path)
    full_text = []
    
    meta = doc.metadata or {}
    title = meta.get("title", "")
    author = meta.get("author", "")
    
    full_text.append(f"# {title if title else os.path.basename(pdf_path)}")
    if author:
        full_text.append(f"**Авторы:** {author}\n")
    full_text.append(f"**Файл:** `{os.path.basename(pdf_path)}`\n")
    full_text.append(f"**Количество страниц:** {len(doc)}\n")
    full_text.append("---\n")
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        # Очистка переносов строк внутри абзацев
        cleaned = re.sub(r'(?<!\n)\n(?!\n)', ' ', text)
        full_text.append(f"\n### Страница {page_num + 1}\n")
        full_text.append(cleaned)
        
    content = "\n".join(full_text)
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(content)
        
    return {
        "pdf_file": os.path.basename(pdf_path),
        "md_file": os.path.basename(out_md_path),
        "pages": len(doc),
        "chars": len(content),
    }

def main():
    pdf_files = [f for f in os.listdir(PAPERS_DIR) if f.endswith(".pdf")]
    print(f"Всего PDF в каталоге: {len(pdf_files)}")
    
    manifest = []
    for f in pdf_files:
        pdf_path = os.path.join(PAPERS_DIR, f)
        base_name = os.path.splitext(f)[0]
        safe_name = "".join(c for c in base_name if c.isalnum() or c in " _-")[:80].strip()
        out_md_path = os.path.join(EXTRACTED_DIR, f"{safe_name}.md")
        
        try:
            info = extract_pdf_to_markdown(pdf_path, out_md_path)
            manifest.append(info)
            print(f"  [OK] {f[:50]}... -> {info['pages']} стр., {info['chars']} симв.")
        except Exception as e:
            print(f"  [Ошибка] {f}: {e}")
            
    manifest_path = os.path.join(EXTRACTED_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\nВсего обработано статей: {len(manifest)}. Манифест: {manifest_path}")

if __name__ == "__main__":
    main()
