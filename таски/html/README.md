# Папка `таски/html` — HTML-документация SAR и импорт в Outline Wiki

Папка хранит готовый HTML-документ технического задания по SAR (`SARDenoising.html`), графики к нему (`figures/`), эталонный пример коллеги (`SentinelDenoising.html`) и скрипт импорта в Outline (`import_html.py`). Временные файлы состояния (`outline-import-state.json`) и секреты (`.env.import`) в репозиторий не коммитятся.

## Состав

- `SARDenoising.html` — ТЗ и аналитический отчёт по предобработке, односнимочному и многовременному обесшумливанию, контролю качества без эталона (Судья 1 / Судья 2) и интеграции Sentinel-1 SAR в контур P0/P1 и `pipeline_core`.
- `figures/` — 9 PNG-графиков, построенных напрямую из верифицированных JSON/CSV/NPZ артефактов проекта.
- `import_html.py` — скрипт разбиения HTML на дерево страниц Outline и загрузки вложений.
- `SentinelDenoising.html` — эталон оформления и структуры (оптический контур HLS S30).
- `Инструкция.docx` — инструкция по выгрузке HTML в Outline.

## Проверка и импорт в Outline

1. Пробный прогон без отправки в сеть:
   ```powershell
   python import_html.py SARDenoising.html --dry-run
   ```
   Ожидаемо: `Pages: 62`, `internal links: 295`, `tables: 54`, `formulas: 248`, `svg: 6`, `0` отсутствующих картинок и `0` битых ссылок.

2. Боевая выгрузка (после получения ID родительского документа в целевой коллекции от руководителя; ключ берётся из переменной окружения `omela-api` без чтения/печати):
   ```powershell
   $env:OUTLINE_API_TOKEN = [Environment]::GetEnvironmentVariable("omela-api", "User")
   python import_html.py SARDenoising.html --url https://wiki.194.113.34.124.nip.io --parent <PARENT_DOC_ID>
   ```
