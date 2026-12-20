# -*- coding: utf-8 -*-
"""Обновленный HTML шаблон для автономного анализатора Sentinel-1 SAR (8 полигонов x 16+ фильтров + произвольный каскадный конструктор)."""

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Sentinel-1 SAR Анализатор: Научные полигоны и Сравнение фильтров</title>
    <link rel="icon" href="data:,">
    <link rel="stylesheet" href="vendor/leaflet.css" onerror="this.onerror=null;this.href='https://unpkg.com/leaflet@1.9.4/dist/leaflet.css';" />
    <link rel="stylesheet" href="vendor/katex.min.css" onerror="this.onerror=null;this.href='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css';" />
    <script src="vendor/leaflet.js" onerror="this.onerror=null;this.src='https://unpkg.com/leaflet@1.9.4/dist/leaflet.js';"></script>
    <script src="vendor/katex.min.js" onerror="this.onerror=null;this.src='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js';"></script>
    <script src="vendor/auto-render.min.js" onerror="this.onerror=null;this.src='https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js';"></script>
    <script src="vendor/marked.min.js" onerror="this.onerror=null;this.src='https://cdn.jsdelivr.net/npm/marked@14.1.2/lib/marked.umd.min.js';"></script>
    <style>
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }
        body, html {
            height: 100%;
            width: 100%;
            overflow: hidden;
            display: flex;
            background: #121217;
            color: #e0e0e8;
        }
        #sidebar {
            width: 500px;
            height: 100%;
            background: #181820;
            padding: 16px;
            overflow-y: auto;
            box-shadow: 3px 0 16px rgba(0,0,0,0.5);
            z-index: 2000;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        #sidebar::-webkit-scrollbar {
            width: 6px;
        }
        #sidebar::-webkit-scrollbar-thumb {
            background: #3a3a4c;
            border-radius: 3px;
        }
        #map-container {
            flex: 1;
            height: 100%;
            position: relative;
            background: #0a0a0f;
        }
        #map {
            height: 100%;
            width: 100%;
        }
        .leaflet-image-layer {
            image-rendering: -webkit-optimize-contrast;
            image-rendering: crisp-edges;
        }
        h1 {
            font-size: 1.15rem;
            color: #ffffff;
            border-bottom: 2px solid #3d5afe;
            padding-bottom: 6px;
            line-height: 1.3;
        }
        .mode-tab-bar {
            display: flex;
            gap: 6px;
            background: #121217;
            padding: 4px;
            border-radius: 8px;
            border: 1px solid #2f2f3d;
        }
        .tab-btn {
            flex: 1;
            padding: 7px 4px;
            font-size: 0.72rem;
            font-weight: 700;
            border-radius: 6px;
            border: 1px solid transparent;
            cursor: pointer;
            background: #1c1c24;
            color: #9fa8da;
            transition: all 0.2s ease;
            text-align: center;
            white-space: nowrap;
        }
        .tab-btn:hover {
            background: #252532;
            color: #ffffff;
        }
        .tab-btn.active {
            background: #3d5afe;
            color: #ffffff;
            border-color: #536dfe;
        }
        .section {
            background: #23232e;
            border-radius: 8px;
            padding: 12px;
            border: 1px solid #2f2f3d;
        }
        .section-title {
            font-size: 0.82rem;
            font-weight: 700;
            color: #8c9eff;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        select {
            width: 100%;
            background: #1a1a24;
            color: #ffffff;
            border: 1px solid #3c3c4e;
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 0.8rem;
            outline: none;
            cursor: pointer;
        }
        select:focus {
            border-color: #536dfe;
        }
        .desc-box {
            font-size: 0.76rem;
            line-height: 1.4;
            color: #b0bec5;
            margin-top: 6px;
            background: #1a1a24;
            padding: 8px;
            border-radius: 6px;
            border-left: 3px solid #3d5afe;
        }
        .radio-group {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 6px;
        }
        .radio-btn {
            background: #1c1c26;
            padding: 6px 8px;
            border-radius: 6px;
            font-size: 0.74rem;
            border: 1px solid #323242;
            cursor: pointer;
            text-align: center;
            user-select: none;
            transition: all 0.15s ease;
        }
        .radio-btn:hover {
            background: #282836;
            border-color: #5c6bc0;
        }
        .radio-btn.active {
            background: #3d5afe;
            color: #ffffff;
            font-weight: 600;
            border-color: #536dfe;
        }
        .mini-toggle-group {
            display: inline-flex;
            background: #171720;
            border-radius: 4px;
            border: 1px solid #2f2f3d;
            padding: 2px;
        }
        .mini-toggle {
            padding: 3px 8px;
            font-size: 0.70rem;
            font-weight: 600;
            border: none;
            background: transparent;
            color: #9fa8da;
            cursor: pointer;
            border-radius: 3px;
            transition: all 0.15s ease;
        }
        .mini-toggle.active {
            background: #00e676;
            color: #000000;
        }
        .preset-pill-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            margin: 4px 0 6px 0;
        }
        .preset-pill {
            padding: 3px 6px;
            font-size: 0.68rem;
            background: #252535;
            border: 1px solid #3c3c50;
            color: #b0bec5;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .preset-pill:hover {
            background: #3949ab;
            color: #ffffff;
            border-color: #5c6bc0;
        }
        .stage-row {
            display: flex;
            align-items: center;
            gap: 6px;
            background: #1a1a24;
            padding: 4px 6px;
            border-radius: 4px;
            border: 1px solid #2a2a3c;
        }
        .stage-label {
            font-size: 0.70rem;
            font-weight: bold;
            color: #8c9eff;
            min-width: 48px;
        }
        .stage-select {
            flex: 1;
            background: #252535;
            color: #ffffff;
            border: 1px solid #3c3c50;
            border-radius: 4px;
            padding: 4px;
            font-size: 0.72rem;
        }
        .stage-del-btn {
            background: #c62828;
            color: #ffffff;
            border: none;
            border-radius: 3px;
            width: 22px;
            height: 22px;
            font-size: 0.70rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .stage-del-btn:hover {
            background: #e53935;
        }
        .stage-box {
            display: flex;
            flex-direction: column;
            background: #181824;
            border: 1px solid #2d2d3f;
            border-radius: 4px;
            padding: 4px 6px;
            gap: 4px;
        }
        .stage-settings-btn {
            background: #263238;
            border: 1px solid #455a64;
            color: #eceff1;
            border-radius: 3px;
            width: 22px;
            height: 22px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .stage-settings-btn:hover {
            background: #37474f;
            border-color: #8c9eff;
        }
        .stage-settings-btn.active {
            background: #3949ab;
            border-color: #8c9eff;
            color: #ffffff;
        }
        .kwarg-drawer {
            display: flex;
            flex-direction: column;
            gap: 4px;
            background: #101018;
            border: 1px solid #282838;
            border-radius: 4px;
            padding: 6px 8px;
            font-size: 0.70rem;
            margin-top: 2px;
        }
        .kwarg-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .kwarg-label {
            color: #9fa8da;
        }
        .kwarg-input {
            background: #1b1b26;
            border: 1px solid #3c3c52;
            color: #e0e0e0;
            border-radius: 3px;
            padding: 2px 4px;
            font-size: 0.70rem;
            text-align: right;
        }
        .action-btn {
            padding: 6px 10px;
            font-size: 0.72rem;
            border: none;
            border-radius: 4px;
            color: #ffffff;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .action-btn:hover {
            opacity: 0.9;
        }
        .metrics-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.72rem;
            margin-top: 6px;
        }
        .filter-btn {
            background: #1e1f2b;
            border: 1px solid #3d3d52;
            color: #9fa8da;
            padding: 3px 8px;
            font-size: 0.70rem;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .filter-btn.active, .filter-btn:hover {
            background: #3d5afe;
            border-color: #536dfe;
            color: #ffffff;
        }
        .metrics-table th, .metrics-table td {
            padding: 5px 6px;
            text-align: right;
            border-bottom: 1px solid #323242;
            white-space: nowrap;
        }
        .metrics-table th:first-child, .metrics-table td:first-child {
            text-align: left;
            position: sticky;
            left: 0;
            background: #23232e;
            z-index: 2;
        }
        .metrics-table th {
            color: #8c9eff;
            font-weight: 600;
            background: #1b1b24;
        }
        .math-box {
            font-size: 0.76rem;
            line-height: 1.45;
            color: #c5cae9;
            max-height: 220px;
            overflow-y: auto;
            background: #171720;
            padding: 10px;
            border-radius: 6px;
            border: 1px solid #2e2e40;
        }
        input[type=range] {
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            background: #2f2f3d;
            border-radius: 3px;
            outline: none;
        }
        input[type=range]::-webkit-slider-thumb {
            -webkit-appearance: none;
            appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #00e676;
            cursor: pointer;
            box-shadow: 0 0 8px rgba(0, 230, 118, 0.7);
        }
        #swipe-divider {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 3px;
            background: #00e676;
            z-index: 1000;
            cursor: ew-resize;
            box-shadow: 0 0 10px rgba(0, 230, 118, 0.6);
            left: 50%;
        }
        #swipe-handle {
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            width: 36px;
            height: 36px;
            background: #181820;
            border: 2px solid #00e676;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #00e676;
            font-size: 14px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.5);
            user-select: none;
            pointer-events: none;
        }
        .pipeline-badge {
            position: absolute;
            top: 14px;
            padding: 6px 14px;
            background: rgba(24, 24, 32, 0.85);
            color: #ffffff;
            border-radius: 6px;
            font-size: 0.85rem;
            font-weight: 600;
            z-index: 999;
            backdrop-filter: blur(4px);
            border: 1px solid rgba(255,255,255,0.15);
            pointer-events: none;
        }
        #badge-left {
            left: 60px;
            border-left: 3px solid #3d5afe;
        }
        #badge-right {
            right: 20px;
            border-right: 3px solid #00e676;
        }
    </style>
</head>
<body>
    <div id="sidebar">
        <h1>Sentinel-1 SAR Анализатор</h1>

        <div class="mode-tab-bar">
            <button id="mode-tab-gis" class="tab-btn active" onclick="switchMode('gis')">🗺️ Карты S1</button>
            <button id="mode-tab-bench" class="tab-btn" onclick="switchMode('bench')">📚 Эталоны</button>
            <button id="mode-tab-ablation" class="tab-btn" onclick="switchMode('ablation')">🏆 Абляция (49)</button>
        </div>

        <!-- GIS MODE CONTROLS -->
        <div id="gis-controls" style="display: flex; flex-direction: column; gap: 12px;">
            <div class="section">
                <div class="section-title">1. Полигон ландшафта, Сезон и Подложка</div>
                <div style="font-size: 0.78rem; color: #9fa8da; margin-bottom: 4px;">Полигон:</div>
                <select id="quadrant-select" style="margin-bottom: 8px;"></select>

                <div style="font-size: 0.78rem; color: #9fa8da; margin-bottom: 4px;">Сезон (Sentinel-1 RTC временной срез):</div>
                <select id="season-select" onchange="onSeasonChange(this.value)" style="margin-bottom: 8px;">
                    <option value="spring">Весна (Апрель/Май, активная вегетация)</option>
                    <option value="summer">Лето (Июль/Август, засушливый период)</option>
                    <option value="autumn">Осень (Октябрь/Ноябрь, увлажненная почва)</option>
                    <option value="winter">Зима (Январь/Февраль, промерзание/снежный покров)</option>
                </select>

                <div style="font-size: 0.78rem; color: #9fa8da; margin-bottom: 4px;">Оптическая подложка карты:</div>
                <select id="basemap-select" onchange="onBasemapChange(this.value)" style="margin-bottom: 4px;">
                    <option value="esri" selected>🛰️ Esri World Imagery (Высокое разрешение)</option>
                    <option value="seasonal_gibs">🌍 Сезонная оптическая (NASA GIBS TrueColor под выбранный сезон)</option>
                    <option value="osm">🗺️ OpenStreetMap (Картографическая схема)</option>
                    <option value="none">⬛ Отключить подложку (Темный фон)</option>
                </select>
                <div id="basemap-date-badge" style="font-size: 0.70rem; color: #80cbc4; margin-bottom: 8px;">📅 Дата оптической подложки: 2023-04-15 (Синхронизировано с сезоном)</div>

                <div id="quadrant-desc" class="desc-box"></div>
            </div>

            <div class="section">
                <div class="section-title">2. Пайплайны для шторки A | B</div>
                <div style="font-size: 0.78rem; color: #9fa8da; margin-bottom: 4px;">Слева (A - Синяя метка):</div>
                <select id="pipe-a-select" style="margin-bottom: 8px;"></select>

                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <div style="font-size: 0.78rem; color: #00e676; font-weight: bold;">Справа (B - Зеленая метка):</div>
                    <div class="mini-toggle-group">
                        <button id="b-mode-preset-btn" class="mini-toggle active" onclick="setBMode('preset')">Готовые</button>
                        <button id="b-mode-custom-btn" class="mini-toggle" onclick="setBMode('custom')">⚙️ Конструктор</button>
                    </div>
                </div>

                <!-- B PRESET DROPDOWN -->
                <div id="b-preset-wrap">
                    <select id="pipe-b-select"></select>
                </div>

                <!-- B CUSTOM CASCADE BUILDER -->
                <div id="b-custom-wrap" style="display: none; flex-direction: column; gap: 8px; margin-top: 4px;">
                    <div style="font-size: 0.72rem; color: #8c9eff;">Рекомендуемые каскады (из 1884 тестов + НИР):</div>
                    <div class="preset-pill-bar">
                        <button class="preset-pill" onclick="applyPreset(['JOINT_FTV', 'RESNET'])">FTV → RES (Парето)</button>
                        <button class="preset-pill" onclick="applyPreset(['RPCA_IALM', 'RESNET'])">RPCA → RES (НИР)</button>
                        <button class="preset-pill" onclick="applyPreset(['JOINT_FTV', 'MER_DENSE'])">FTV → MERLIN CNN</button>
                        <button class="preset-pill" onclick="applyPreset(['RPCA_IALM', 'BILATERAL'])">RPCA → BIL</button>
                        <button class="preset-pill" onclick="applyPreset(['BILATERAL', 'JOINT_FTV', 'BILATERAL'])">BIL → FTV → BIL</button>
                        <button class="preset-pill" onclick="applyPreset(['RESTORMER', 'RESNET'])">Restormer → ResNet</button>
                    </div>

                    <div style="font-size: 0.72rem; color: #c5cae9; font-weight: 600;">Последовательность этапов (с настройкой kwargs):</div>
                    <div id="custom-stages-list" style="display: flex; flex-direction: column; gap: 6px; max-height: 260px; overflow-y: auto;"></div>

                    <div style="display: flex; gap: 6px;">
                        <button class="action-btn" onclick="addCustomStage()" style="flex: 2; background: #283593;">➕ Добавить этап</button>
                        <button class="action-btn" onclick="clearCustomStages()" style="flex: 1; background: #37474f;">🗑 Сброс</button>
                    </div>

                    <button id="run-custom-btn" class="action-btn" onclick="runCustomPipeline()" style="background: #00c853; color: #000; font-weight: bold; padding: 8px; font-size: 0.8rem;">
                        ▶ Вычислить и применить к слою B
                    </button>

                    <div id="custom-status-box" style="font-size: 0.72rem; padding: 6px; border-radius: 4px; background: #171720; border: 1px solid #2e2e40; display: none;">
                        <div id="custom-status-text" style="color: #69f0ae; font-weight: bold;"></div>
                        <div id="custom-status-backend" style="color: #9fa8da; font-size: 0.68rem; margin-top: 2px;"></div>
                    </div>
                </div>
            </div>

            <div class="section">
                <div class="section-title">3. Канал отображения</div>
                <div class="radio-group" id="layer-group">
                    <div class="radio-btn active" data-layer="rgb">RGB (VV/VH/Ratio)</div>
                    <div class="radio-btn" data-layer="vv">Радар VV (дБ)</div>
                    <div class="radio-btn" data-layer="vh">Радар VH (дБ)</div>
                    <div class="radio-btn" data-layer="ratio">Ratio (VV - VH)</div>
                    <div class="radio-btn" data-layer="res_ratio">I / R̂ (линейный, coolwarm)</div>
                    <div class="radio-btn" data-layer="res_db">Невязка остатка (дБ, bwr)</div>
                    <div class="radio-btn" data-layer="point_targets" style="grid-column: span 2;">Маска точечных целей (Preserved Targets > 4σ)</div>
                </div>
            </div>

            <div class="section">
                <div class="section-title">
                    <span>4. Прозрачность радарного слоя</span>
                    <span id="opacity-val" style="color: #00e676; font-weight: bold;">100%</span>
                </div>
                <input type="range" id="opacity-slider" min="0" max="100" value="100">
                <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #9fa8da; margin-top: 4px;">
                    <span>0% (Только рельеф Esri)</span>
                    <span>50% (Совмещение с рельефом)</span>
                    <span>100% (Только радар)</span>
                </div>
            </div>

            <div class="section">
                <div class="section-title">5. Численные метрики качества</div>
                <div id="gis-pair-comparison" style="margin-bottom: 12px;"></div>
                <div style="display: flex; gap: 6px; margin-bottom: 8px;">
                    <button class="filter-btn active" id="btn-metric-all" onclick="setMetricFilter('all')">Все метрики</button>
                    <button class="filter-btn" id="btn-metric-judges" onclick="setMetricFilter('judges')">Система Трех Судей</button>
                    <button class="filter-btn" id="btn-metric-classic" onclick="setMetricFilter('classic')">Классические метрики</button>
                </div>
                <div style="font-size: 0.72rem; color: #9fa8da; margin-bottom: 6px; font-weight: 600;">Сводная таблица всех фильтров:</div>
                <div style="overflow-x: auto; max-width: 100%;">
                <table class="metrics-table">
                    <thead></thead>
                    <tbody id="metrics-body"></tbody>
                </table>
                </div>
                <div style="font-size: 0.72rem; color: #9fa8da; margin-top: 6px; line-height: 1.35;">
                    • <b>ENL</b>: эквивалентное число отсчетов (чем выше, тем сильнее сглаживание)<br>
                    • <b>EPI</b>: сохранение резких границ (идеал → 1.0)<br>
                    • <b>Bias</b>: радиометрическое смещение (идеал 0.00 дБ)<br>
                    • <b>PSNR / SSIM</b>: объективное качество относительно физического Ground Truth
                </div>
            </div>

            <div class="section">
                <div class="section-title">6. Математическая спецификация</div>
                <div class="math-box">
                    <b>1. Мультипликативный спекл:</b><br>
                    $$I(s) = R(s) \\cdot u(s), \\quad u \\sim \\Gamma(L, 1/L)$$
                    Для Sentinel-1 IW GRD $L \\approx 4.4$, $\\operatorname{Var}(u) = 1/L = 0.2273$.<br><br>

                    <b>2. Физический Ground Truth в SAR:</b><br>
                    Одиночного снимка без спекла в физике радара не существует. Эталон вычисляется многопроходным усреднением $T$ независимых витков в GEE:
                    $$X^*(s) = \\frac{1}{T} \\sum_{t=1}^T I_t(s), \\quad \\operatorname{Var}\\left(\\frac{X^*}{R}\\right) = \\frac{1}{T \\cdot L} \\to 0$$<br>

                    <b>3. Joint FTV-SARP Gamma:</b><br>
                    Функционал в переменной $v = \\ln R$:
                    $$\\min_{v} \\left( \\|\\nabla^\\alpha \\mathbf{v}\\|_1 + \\lambda(s) \\sum (v + I e^{-v}) \\right)$$
                    • $\\alpha = 1.25$, $K=11$ (Грюнвальд-Летников): подавляет ступенчатость ROF, сохраняя контуры.<br>
                    • Адаптивные веса SARP $\\lambda(s) \\in [3.50, 11.50]$ предотвращают размытие деталей.<br>
                    • CFAR-фильтр точечных отражателей ($I > \\mu + 5.5\\sigma$).
                </div>
            </div>
        </div>

        <!-- BENCHMARK MODE CONTROLS -->
        <div id="bench-sidebar-content" style="display: none; flex-direction: column; gap: 12px;">
            <div class="section">
                <div class="section-title">1. Выбор статьи / бенчмарка</div>
                <select id="bench-select"></select>
                <div id="bench-paper-tag" style="font-size: 0.74rem; color: #ffb74d; margin-top: 6px; font-weight: 600;"></div>
            </div>

            <div class="section">
                <div class="section-title">2. Слои для попиксельной шторки</div>
                <div style="font-size: 0.78rem; color: #9fa8da; margin-bottom: 4px;">Слева (A - Синяя метка):</div>
                <select id="bench-pipe-a" style="margin-bottom: 8px;"></select>

                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                    <div style="font-size: 0.78rem; color: #00e676; font-weight: bold;">Справа (B - Зеленая метка):</div>
                    <div class="mini-toggle-group">
                        <button id="bench-b-mode-preset-btn" class="mini-toggle active" onclick="setBenchBMode('preset')">Готовые</button>
                        <button id="bench-b-mode-custom-btn" class="mini-toggle" onclick="setBenchBMode('custom')">⚙️ Конструктор</button>
                    </div>
                </div>

                <!-- BENCH B PRESET DROPDOWN -->
                <div id="bench-b-preset-wrap">
                    <select id="bench-pipe-b"></select>
                </div>

                <!-- BENCH B CUSTOM CASCADE BUILDER -->
                <div id="bench-b-custom-wrap" style="display: none; flex-direction: column; gap: 8px; margin-top: 4px;">
                    <div style="font-size: 0.72rem; color: #8c9eff;">Рекомендуемые каскады (из 1884 тестов + НИР):</div>
                    <div class="preset-pill-bar">
                        <button class="preset-pill" onclick="applyBenchPreset(['FTV', 'RES'])">FTV → RES</button>
                        <button class="preset-pill" onclick="applyBenchPreset(['RPCA', 'RES'])">RPCA → RES</button>
                        <button class="preset-pill" onclick="applyBenchPreset(['FTV', 'MER'])">FTV → MERLIN CNN</button>
                        <button class="preset-pill" onclick="applyBenchPreset(['FTV', 'BIL'])">FTV → BIL</button>
                        <button class="preset-pill" onclick="applyBenchPreset(['BIL', 'FTV', 'BIL'])">BIL → FTV → BIL</button>
                        <button class="preset-pill" onclick="applyBenchPreset(['RST', 'RES'])">Restormer → ResNet</button>
                    </div>

                    <div style="font-size: 0.72rem; color: #c5cae9; font-weight: 600;">Последовательность этапов (с настройкой kwargs):</div>
                    <div id="bench-custom-stages-list" style="display: flex; flex-direction: column; gap: 6px; max-height: 260px; overflow-y: auto;"></div>

                    <div style="display: flex; gap: 6px;">
                        <button class="action-btn" onclick="addBenchCustomStage()" style="flex: 2; background: #283593;">➕ Добавить этап</button>
                        <button class="action-btn" onclick="clearBenchCustomStages()" style="flex: 1; background: #37474f;">🗑 Сброс</button>
                    </div>

                    <button id="bench-run-custom-btn" class="action-btn" onclick="runBenchCustomPipeline()" style="background: #00c853; color: #000; font-weight: bold; padding: 8px; font-size: 0.8rem;">
                        ▶ Вычислить и применить к слою B
                    </button>

                    <div id="bench-custom-status-box" style="font-size: 0.72rem; padding: 6px; border-radius: 4px; background: #171720; border: 1px solid #2e2e40; display: none;">
                        <div id="bench-custom-status-text" style="color: #69f0ae; font-weight: bold;"></div>
                        <div id="bench-custom-status-backend" style="color: #9fa8da; font-size: 0.68rem; margin-top: 2px;"></div>
                    </div>
                </div>
            </div>

            <div class="section">
                <div class="section-title">3. Сравнение метрик выбранных слоев</div>
                <div id="bench-pair-metrics" class="desc-box"></div>
            </div>

            <div class="section">
                <div class="section-title">4. Сводная таблица всех методов</div>
                <div style="overflow-x: auto; max-height: 240px;">
                    <table class="metrics-table" id="bench-metrics-table" style="font-size: 0.72rem; width: 100%;">
                        <thead></thead>
                        <tbody id="bench-metrics-body"></tbody>
                    </table>
                </div>
            </div>

            <div class="section">
                <div class="section-title">5. Физическая суть эксперимента</div>
                <div id="bench-paper-desc" class="desc-box" style="font-size: 0.78rem; line-height: 1.45;"></div>
            </div>
        </div>

        <!-- ABLATION MODE CONTROLS -->
        <div id="ablation-sidebar-content" style="display: none; flex-direction: column; gap: 12px;">
            <div class="section">
                <div class="section-title">1. Сводка абляций по всем методам</div>
                <div id="ablation-summary-stats" class="desc-box" style="font-size: 0.76rem; line-height: 1.4;">
                    Загрузка результатов абляции...
                </div>
            </div>
            <div class="section">
                <div class="section-title">2. Фильтр и сортировка</div>
                <div style="font-size: 0.75rem; color: #9fa8da; margin-bottom: 4px;">Поиск по названию или ID:</div>
                <input id="ablation-search" type="text" placeholder="например: sdd_ql, merlin, tau_v..." oninput="renderAblationTable()" style="width: 100%; background: #1a1a24; color: #fff; border: 1px solid #3c3c4e; border-radius: 6px; padding: 7px; font-size: 0.80rem; margin-bottom: 8px;" />
                <div style="font-size: 0.75rem; color: #9fa8da; margin-bottom: 4px;">Категория метода:</div>
                <select id="ablation-cat-filter" onchange="renderAblationTable()" style="margin-bottom: 8px;">
                    <option value="all">Все категории</option>
                    <option value="spatial">spatial (пространственные)</option>
                    <option value="variational">variational (вариационные / PDE)</option>
                    <option value="nonlocal">nonlocal (нелокальные / BM3D / WNNM)</option>
                    <option value="dl">dl (нейросети)</option>
                    <option value="cascade">cascade (каскады)</option>
                    <option value="multitemp">multitemp (мультитемпоральные)</option>
                    <option value="matrix">matrix (RPCA)</option>
                    <option value="raw">raw (исходные данные)</option>
                </select>
                <div style="font-size: 0.75rem; color: #9fa8da; margin-bottom: 4px;">Сортировка таблицы:</div>
                <select id="ablation-sort" onchange="renderAblationTable()">
                    <option value="rmse_asc">Лучший RMSE (%) ↑</option>
                    <option value="score_desc">Скор Судьи 1 [0..1] ↓</option>
                    <option value="pass_desc">PASS из 8 сцен ↓</option>
                    <option value="delta_rmse_asc">Макс. выигрыш ΔRMSE (%) ↓</option>
                    <option value="enl_desc">Лучший ENL ↓</option>
                    <option value="epi_desc">Лучший EPI (границы) ↓</option>
                    <option value="name_asc">По имени фильтра (A→Я)</option>
                </select>
            </div>
            <div class="section">
                <div class="section-title">3. Интерактивный запуск</div>
                <div class="desc-box" style="font-size: 0.74rem; line-height: 1.45;">
                    Нажмите <b>▶ На карту B</b> в любой строке справа — выбранный фильтр переключится в <b>Конструктор (B)</b> с лучшими <code>kwargs</code> из абляции и сразу запустит расчёт на текущем полигоне через <code>sar_server.py</code>.
                </div>
            </div>
        </div>
    </div>

    <!-- MAIN VIEW CONTAINER: GIS MAP -->
    <div id="map-container">
        <div id="badge-left" class="pipeline-badge">Pipeline A</div>
        <div id="badge-right" class="pipeline-badge">Pipeline B</div>
        <div id="swipe-divider">
            <div id="swipe-handle">⮜ ⮞</div>
        </div>
        <div id="map"></div>
    </div>

    <!-- MAIN VIEW CONTAINER: BENCHMARKS (1:1 PIXEL SPACE) -->
    <div id="benchmarks-container" style="display: none; flex: 1; height: 100%; position: relative; background: #0c0c12; overflow-y: auto; padding: 24px;">
        <div style="max-width: 1100px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; width: 100%;">
            <div style="background: #181822; border-radius: 8px; padding: 20px; border: 1px solid #2f2f3d;">
                <div style="margin-bottom: 14px;">
                    <h2 id="bench-title-text" style="color: #ffffff; font-size: 1.15rem; margin-bottom: 4px;"></h2>
                    <div style="font-size: 0.76rem; color: #00e676; font-weight: 600;">✓ Просмотр в чистом пиксельном пространстве (1:1), без искажения гео-картами</div>
                </div>

                <div style="font-size: 0.8rem; color: #8c9eff; font-weight: 700; margin: 16px 0 8px 0; display: flex; justify-content: space-between; align-items: center;">
                    <span>🔍 Попиксельная интерактивная шторка сравнения:</span>
                </div>

                <div id="bench-canvas-wrap" style="position: relative; width: 512px; height: 512px; max-width: 100%; margin: 0 auto; background: #000; border: 1px solid #3c3c4e; border-radius: 6px; overflow: hidden; user-select: none;">
                    <img id="bench-img-b" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: contain;" />
                    <img id="bench-img-a" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; object-fit: contain;" />
                    <div id="bench-divider" style="position: absolute; top: 0; bottom: 0; width: 3px; background: #00e676; z-index: 100; cursor: ew-resize; left: 50%; box-shadow: 0 0 10px rgba(0,230,118,0.6);">
                        <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); width: 32px; height: 32px; background: #181820; border: 2px solid #00e676; border-radius: 50%; display: flex; align-items: center; justify-content: center; color: #00e676; font-size: 12px; font-weight: bold;">⮜ ⮞</div>
                    </div>
                    <div id="bench-badge-a" class="pipeline-badge" style="left: 14px; top: 14px;">A</div>
                    <div id="bench-badge-b" class="pipeline-badge" style="right: 14px; top: 14px;">B</div>
                </div>

                <div style="margin-top: 24px;">
                    <div style="font-size: 0.8rem; color: #8c9eff; font-weight: 700; margin-bottom: 8px;">
                        📊 Полный сравнительный ряд из оригинальной публикации (arXiv):
                    </div>
                    <div style="background: #121217; padding: 12px; border-radius: 6px; border: 1px solid #282836; text-align: center; overflow-x: auto;">
                        <img id="bench-strip-img" style="max-width: 100%; height: auto; border-radius: 4px;" />
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- MAIN VIEW CONTAINER: ABLATION BEST RESULTS ACROSS ALL METHODS -->
    <div id="ablation-container" style="display: none; flex: 1; height: 100%; position: relative; background: #0c0c12; overflow-y: auto; padding: 20px;">
        <div style="max-width: 1440px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; width: 100%;">
            <div style="background: #181822; border-radius: 8px; padding: 18px; border: 1px solid #2f2f3d;">
                <div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 10px; margin-bottom: 12px;">
                    <div>
                        <h2 style="color: #ffffff; font-size: 1.15rem; margin-bottom: 4px;">🏆 Лучшие результаты абляции по всем методам реестра</h2>
                        <div style="font-size: 0.76rem; color: #80cbc4;">Сравнение базовых параметров (default) и экстремального подбора (kwargs) по 8 весенним сценам Sentinel-1 IW GRD</div>
                    </div>
                    <div id="ablation-header-badge" style="font-size: 0.75rem; color: #00e676; font-weight: 700; background: #12241c; border: 1px solid #00e676; padding: 4px 10px; border-radius: 6px;"></div>
                </div>
                <div style="overflow-x: auto;">
                    <table class="metrics-table" id="ablation-all-table" style="font-size: 0.75rem; width: 100%;">
                        <thead>
                            <tr>
                                <th style="text-align: left;">Метод / ID</th>
                                <th style="text-align: left;">Категория</th>
                                <th style="text-align: left;">База → Лучшие kwargs</th>
                                <th style="text-align: center;">Статус (База → Лучш.)</th>
                                <th style="text-align: right;">RMSE % (База → Лучш.)</th>
                                <th style="text-align: right;">ΔRMSE %</th>
                                <th style="text-align: right;">MSE ln</th>
                                <th style="text-align: right;">ENL (База → Лучш.)</th>
                                <th style="text-align: right;">EPI</th>
                                <th style="text-align: right;">Δρ(1)</th>
                                <th style="text-align: right;">|Bias| дБ</th>
                                <th style="text-align: left;">Эффект</th>
                                <th style="text-align: center;">Запуск</th>
                            </tr>
                        </thead>
                        <tbody id="ablation-all-body"></tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <script src="data.js"></script>
    <script src="data_part2.js"></script>
    <script src="data_part3.js"></script>
    <script src="data_part4.js"></script>
    <script src="data_part5.js"></script>
    <script>
        const DATA = window.DATA || __DATA_JSON__;
        const _INLINE_FILTER_META = __FILTER_METADATA_JSON__;
        window.FILTER_METADATA = (Array.isArray(_INLINE_FILTER_META) && _INLINE_FILTER_META.length > 0)
            ? _INLINE_FILTER_META
            : (window.FILTER_METADATA || null);
        const _INLINE_ABLATION_BEST = __ABLATION_BEST_JSON__;
        window.ABLATION_BEST = (_INLINE_ABLATION_BEST && Array.isArray(_INLINE_ABLATION_BEST.methods) && _INLINE_ABLATION_BEST.methods.length > 0)
            ? _INLINE_ABLATION_BEST
            : (window.ABLATION_BEST || { count: 0, methods: [] });

        if (!DATA || Object.keys(DATA).length === 0) {
            document.body.innerHTML = `
                <div style="padding: 40px; color: #ff5252; font-family: -apple-system, sans-serif; background: #121217; height: 100vh;">
                    <h2>⚠️ Файл данных 'data.js' не загружен</h2>
                    <p style="color: #e0e0e8; margin-top: 10px; font-size: 1rem;">
                        Для работы анализатора необходимо, чтобы файл <b>data.js</b> находился в той же папке, что и <b>index.html</b>.
                    </p>
                    <p style="color: #9fa8da; margin-top: 10px; font-size: 0.9rem;">
                        Запустите генерацию данных командой в консоли:<br>
                        <code style="background: #1e1e28; padding: 6px 10px; border-radius: 4px; color: #00e676; display: inline-block; margin-top: 6px;">python build_full_benchmark.py</code><br>
                        или запустите файл <b>generate_html.bat</b>.
                    </p>
                </div>
            `;
            throw new Error("data.js is required and missing");
        }

        // Автоматическая привязка pipelines для обратной совместимости
        for (const k in DATA) {
            if (!k.startsWith('_')) {
                const sc = DATA[k];
                if (!sc.pipelines && sc.seasons) {
                    const defSeason = sc.seasons['spring'] ? 'spring' : Object.keys(sc.seasons)[0];
                    sc.pipelines = sc.seasons[defSeason];
                }
            }
        }

        const quadKeys = Object.keys(DATA).filter(k => !k.startsWith('_'));
        let currentMode = "gis";
        let currentQuad = quadKeys[0];
        let currentSeason = "spring";
        let currentPipeA = "raw";
        let currentPipeB = "gamma";
        let currentLayer = "rgb";
        let splitPct = 50.0;
        let currentMetricGroup = 'all';

        function setMetricFilter(group) {
            currentMetricGroup = group;
            document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
            const btn = document.getElementById('btn-metric-' + group);
            if (btn) btn.classList.add('active');
            updateMetricsTable();
        }

        let seasonalAImageUrl = null;
        let seasonalAMetrics = null;

        // Custom Cascade State for Layer B (GIS mode)
        let bMode = "preset"; // "preset" | "custom"
        let isCustomBActive = false;
        let customBImageUrl = null;
        let customBMetrics = null;

        // Custom Cascade State for Layer B (Benchmark mode)
        let benchBMode = "preset";
        let isBenchCustomBActive = false;
        let benchCustomBImageUrl = null;
        let benchCustomBMetrics = null;

        // Динамическое построение списка доступных фильтров из единого реестра Python
        const FILTER_OPTIONS = (window.FILTER_METADATA && Array.isArray(window.FILTER_METADATA) && window.FILTER_METADATA.length > 0)
            ? window.FILTER_METADATA.map(f => ({
                id: f.id.toUpperCase(),
                name: f.name,
                kwargs: f.default_kwargs || {}
            }))
            : [
                { id: "JOINT_FTV", name: "Joint FTV-SARP (α=1.25, SARP)" },
                { id: "RESNET", name: "ML: SAR-ResNet (Vitale et al.)" },
                { id: "MER_DENSE", name: "ML: MERLIN Dense-Dilated" },
                { id: "RESTORMER", name: "ML: SAR-Restormer V2" },
                { id: "YOLO26_S", name: "2026: YOLO26-Small" },
                { id: "GAMMA_MAP", name: "Gamma MAP" },
                { id: "LEE", name: "Lee Filter" }
            ];

        function getDefaultKwargs(op) {
            const up = String(op || "").toUpperCase();
            if (window.FILTER_METADATA && Array.isArray(window.FILTER_METADATA)) {
                const found = window.FILTER_METADATA.find(f => f.id.toUpperCase() === up || (f.id.toUpperCase().replace(/_/g, '') === up.replace(/_/g, '')));
                if (found && found.default_kwargs && Object.keys(found.default_kwargs).length > 0) {
                    return { ...found.default_kwargs };
                }
            }
            switch (up) {
                case "BXC": return { w: 5 };
                case "MED": return { w: 5 };
                case "LEE": return { w: 5, looks: 4.4 };
                case "ENH_LEE": return { w: 5, looks: 4.4, k: 1.0 };
                case "KUA": return { w: 5, looks: 4.4 };
                case "FRO": return { w: 5, damping: 2.0 };
                case "ENH_FRO": return { w: 5, looks: 4.4, damping: 2.0 };
                case "BIL": return { w: 5, sigma_s: 2.0, sigma_r: 0.15 };
                case "GMAP": return { w: 5, looks: 4.4 };
                case "FTV": return { alpha: 1.25, n_iter: 15, K: 11 };
                case "RPCA": return { max_iter: 12, tol: 0.0005 };
                case "RPCA_S": return { max_iter: 12, tol: 0.0005 };
                case "RES": return { _model: true, arch: "SAR-ResNet (17 слоев)", features: 64, weights: "sar_resnet_vitale.pth", info: "Остаточная сеть (Vitale et al.). Supervised-обучение на синтетическом мультирельефе с гамма-спеклом." };
                case "MER":
                case "MER_DENSE": return { _model: true, arch: "MERLIN Dense-Dilated (Чемпион)", features: 36, dilation: "1,2,3,5,2,1", weights: "sar_merlin_cnn.pth", info: "Каноническая модель MERLIN без потери разрешения (плотные дилатированные блоки)." };
                case "MER_CBAM": return { _model: true, arch: "MERLIN Dual-Attention (CBAM)", features: 32, depth: 3, weights: "merlin_attnunet_cbam.pth", info: "U-Net с канальным и пространственным вниманием CBAM." };
                case "MER_RES": return { _model: true, arch: "MERLIN Deep Res-U-Net", features: 40, depth: 4, weights: "merlin_resunet_deep.pth", info: "Глубокий Res-U-Net с дилатированными блоками." };
                case "MER_BASE": return { _model: true, arch: "MERLIN U-Net Base (Dalsasso)", features: 32, depth: 3, weights: "merlin_unet_base.pth", info: "Классический U-Net с лог-вычитанием спекла." };
                case "MER_BLIND": return { _model: true, arch: "MERLIN Blind-Spot (Legacy)", features: 48, depth: 2, weights: "sar_merlin_blindspot.pth", info: "Исходная сеть со слепым пятном и Softplus." };
                case "MER_GAMMAMLE": return { _model: true, arch: "MERLIN Gamma MLE", features: 36, depth: 6, weights: "sar_merlin_gammamle.pth", info: "Многомасштабная дилатированная сеть (глубина 6)." };
                case "MER_EXTREMEDEEP": return { _model: true, arch: "MERLIN Extreme-Deep 10L", features: 48, depth: 10, weights: "sar_merlin_extremedeep.pth", info: "10 дилатированных блоков, глубокий плотный каскад." };
                case "YOLO26":
                case "YOLO26_S": return { _model: true, arch: "YOLO26-Small (C3k2, DWConv, SiLU)", features: 32, blocks: 3, weights: "sar_yolo26_small.pth", info: "Архитектура YOLO26 для подавления спекла в лог-области." };
                case "YOLO26_N": return { _model: true, arch: "YOLO26-Nano (Ультралегкая)", features: 16, blocks: 2, weights: "sar_yolo26_nano.pth", info: "Ультралегкая сеть для краевого исполнения." };
                case "RST":
                case "RST_V2":
                case "RESTORMER": return { _model: true, arch: "SAR-Restormer V2 (Overhaul)", base_dim: 32, heads: 4, weights: "sar_restormer_v2.pth", info: "Глобальный лог-резидуал, LayerNorm, MDTA-трансформер." };
                default: return {};
            }
        }

        // Карта совместимости легаси-кодов операций с каноническими ID реестра FilterRegistry
        const OP_ALIAS_MAP = {
            "BXC": "BOXCAR", "MED": "MEDIAN", "ENH_LEE": "ENHANCED_LEE", "KUA": "KUAN",
            "FRO": "FROST", "ENH_FRO": "ENHANCED_FROST", "BIL": "BILATERAL",
            "GMAP": "GAMMA_MAP", "FTV": "JOINT_FTV", "RES": "RESNET", "MER": "MER_DENSE",
            "RST": "RESTORMER", "RST_V2": "RESTORMER", "RPCA": "RPCA_IALM", "RPCA_S": "RPCA_SPARSE",
            "YOLO26": "YOLO26_S"
        };

        function canonicalOp(op) {
            const up = String(op || "").toUpperCase();
            return OP_ALIAS_MAP[up] || up;
        }

        function normalizeStage(s) {
            if (typeof s === 'string') {
                const op = canonicalOp(s);
                return { op, kwargs: getDefaultKwargs(op), openSettings: false };
            }
            const op = canonicalOp(s.op || "JOINT_FTV");
            return {
                op,
                kwargs: s.kwargs ? { ...s.kwargs } : getDefaultKwargs(op),
                openSettings: !!s.openSettings
            };
        }

        let customStages = [
            normalizeStage("JOINT_FTV"),
            normalizeStage("RESNET")
        ];

        let benchCustomStages = [
            normalizeStage("JOINT_FTV"),
            normalizeStage("RESNET")
        ];

        // Базовые картографические слои и сезонная оптическая синхронизация
        const seasonalDates = {
            "spring": "2023-04-15",
            "summer": "2023-07-15",
            "autumn": "2023-10-15",
            "winter": "2023-01-15"
        };
        let currentBasemapType = "esri";
        let currentSarOpacity = 1.0;
        let baseTileLayer = null;

        const qSelect = document.getElementById('quadrant-select');
        qSelect.innerHTML = quadKeys.map(k => `<option value="${k}">${DATA[k].title}</option>`).join('');
        qSelect.value = currentQuad;
        populateSeasonSelect();
        populatePipeSelects();

        const map = L.map('map', {
            center: DATA[currentQuad].center,
            zoom: DATA[currentQuad].zoom,
            zoomControl: true
        });

        // Интерактивные контуры и границы всех 8 исследуемых полигонов SAR на глобальной карте
        const scenePolygons = {};
        for (const k of quadKeys) {
            const sc = DATA[k];
            if (sc && sc.bounds) {
                const isCur = (k === currentQuad);
                const poly = L.rectangle(sc.bounds, {
                    color: isCur ? '#00e676' : '#3d5afe',
                    weight: isCur ? 2 : 1,
                    fill: false,
                    fillOpacity: 0.0,
                    dashArray: isCur ? null : '4, 4'
                }).addTo(map);
                poly.bindTooltip(`<b>${sc.title}</b><br>Кликните для перехода к полигону`, { sticky: true });
                poly.on('click', () => {
                    document.getElementById('quadrant-select').value = k;
                    currentQuad = k;
                    onQuadChange();
                });
                scenePolygons[k] = poly;
            }
        }

        function updateBasemapTileLayer() {
            if (baseTileLayer) {
                map.removeLayer(baseTileLayer);
                baseTileLayer = null;
            }
            const dateStr = seasonalDates[currentSeason] || "2023-04-15";
            const badge = document.getElementById('basemap-date-badge');

            if (currentBasemapType === "seasonal_gibs") {
                baseTileLayer = L.tileLayer(`https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/MODIS_Terra_CorrectedReflectance_TrueColor/default/${dateStr}/GoogleMapsCompatible_Level9/{z}/{y}/{x}.jpg`, {
                    maxZoom: 9,
                    maxNativeZoom: 9,
                    attribution: 'NASA GIBS (Terra MODIS TrueColor)'
                }).addTo(map);
                baseTileLayer.bringToBack();
                if (badge) badge.innerText = `📅 Дата оптической подложки: ${dateStr} (NASA GIBS Terra TrueColor, синхронизировано с сезоном)`;
            } else if (currentBasemapType === "esri") {
                baseTileLayer = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
                    maxZoom: 18,
                    attribution: 'Tiles &copy; Esri World Imagery'
                }).addTo(map);
                baseTileLayer.bringToBack();
                if (badge) badge.innerText = `🛰️ Оптическая подложка: Esri World Imagery (Сверхвысокое пространственное разрешение)`;
            } else if (currentBasemapType === "osm") {
                baseTileLayer = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                    maxZoom: 19,
                    attribution: '&copy; OpenStreetMap contributors'
                }).addTo(map);
                baseTileLayer.bringToBack();
                if (badge) badge.innerText = `🗺️ Картографическая подложка: OpenStreetMap`;
            } else {
                if (badge) badge.innerText = `⬛ Оптическая подложка отключена (Темный экран)`;
            }
        }

        updateBasemapTileLayer();

        function onBasemapChange(newType) {
            currentBasemapType = newType;
            updateBasemapTileLayer();
        }

        function setSarOpacity(val) {
            currentSarOpacity = parseFloat(val) / 100.0;
            const label = document.getElementById('opacity-val');
            if (label) label.innerText = `${val}%`;
            if (overlayA) overlayA.setOpacity(currentSarOpacity);
            if (overlayB) overlayB.setOpacity(currentSarOpacity);
        }

        let overlayA = null;
        let overlayB = null;

        function populateSeasonSelect() {
            const q = DATA[currentQuad];
            const select = document.getElementById('season-select');
            if (!select || !q) return;
            const avail = (q.seasons && Object.keys(q.seasons).length > 0) ? Object.keys(q.seasons) : ['spring'];
            const seasonLabels = {
                'spring': '🌱 Весна (Апрель/Май, вегетация)',
                'summer': '☀️ Лето (Июль/Август, засушливый период)',
                'autumn': '🍂 Осень (Октябрь/Ноябрь, увлажненная почва)',
                'winter': '❄️ Зима (Январь/Февраль, промерзание/снег)'
            };
            select.innerHTML = avail.map(key => {
                const label = seasonLabels[key] || ('📅 Временной срез: ' + key);
                return `<option value="${key}" ${key === currentSeason ? 'selected' : ''}>${label}</option>`;
            }).join('');
            if (!avail.includes(currentSeason)) {
                currentSeason = avail[0];
                select.value = currentSeason;
            }
        }

        function populatePipeSelects() {
            const q = DATA[currentQuad];
            const currentPipelines = (q.seasons && q.seasons[currentSeason]) ? q.seasons[currentSeason] : q.pipelines;
            // Служебные ключи (например, маска _point_targets) не являются методами фильтрации
            const pipeKeys = Object.keys(currentPipelines).filter(k => !k.startsWith('_'));
            const selectA = document.getElementById('pipe-a-select');
            const selectB = document.getElementById('pipe-b-select');
            
            const metaMap = {};
            if (typeof FILTER_METADATA !== 'undefined' && Array.isArray(FILTER_METADATA)) {
                FILTER_METADATA.forEach(m => { metaMap[m.id] = m.last_modified; });
            }

            const formatOpt = (k) => {
                const p = currentPipelines[k];
                const dt = metaMap[k] ? ` [${metaMap[k]}]` : '';
                return `<option value="${k}">${p.name}${dt}</option>`;
            };

            selectA.innerHTML = pipeKeys.map(formatOpt).join('');
            selectB.innerHTML = pipeKeys.map(formatOpt).join('');
            
            if (!pipeKeys.includes(currentPipeA)) currentPipeA = pipeKeys[0];
            if (!pipeKeys.includes(currentPipeB)) {
                currentPipeB = pipeKeys.includes("multitemp_gt") ? "multitemp_gt" : (pipeKeys.includes("tau_v") ? "tau_v" : pipeKeys[pipeKeys.length - 1]);
            }
            selectA.value = currentPipeA;
            selectB.value = currentPipeB;
        }

        function switchMode(mode) {
            currentMode = mode;
            const tabGis = document.getElementById('mode-tab-gis');
            const tabBench = document.getElementById('mode-tab-bench');
            const tabAbl = document.getElementById('mode-tab-ablation');
            if (tabGis) tabGis.classList.toggle('active', mode === 'gis');
            if (tabBench) tabBench.classList.toggle('active', mode === 'bench');
            if (tabAbl) tabAbl.classList.toggle('active', mode === 'ablation');

            const gisCtrl = document.getElementById('gis-controls');
            const benchCtrl = document.getElementById('bench-sidebar-content');
            const ablCtrl = document.getElementById('ablation-sidebar-content');
            if (gisCtrl) gisCtrl.style.display = mode === 'gis' ? 'flex' : 'none';
            if (benchCtrl) benchCtrl.style.display = mode === 'bench' ? 'flex' : 'none';
            if (ablCtrl) ablCtrl.style.display = mode === 'ablation' ? 'flex' : 'none';

            const mapCont = document.getElementById('map-container');
            const benchCont = document.getElementById('benchmarks-container');
            const ablCont = document.getElementById('ablation-container');
            if (mapCont) mapCont.style.display = mode === 'gis' ? 'block' : 'none';
            if (benchCont) benchCont.style.display = mode === 'bench' ? 'flex' : 'none';
            if (ablCont) ablCont.style.display = mode === 'ablation' ? 'flex' : 'none';

            if (mode === 'gis') {
                setTimeout(() => { map.invalidateSize(); applyClip(); }, 50);
            } else if (mode === 'bench') {
                updateBenchView();
            } else if (mode === 'ablation') {
                renderAblationTable();
            }
        }

        // =========================================================================
        // PIPELINE BUILDER UI: GIS MODE & BENCHMARK MODE WITH KWARGS
        // =========================================================================
        function setBMode(mode, skipRun = false) {
            bMode = mode;
            if (mode === 'preset') {
                document.getElementById('b-mode-preset-btn').classList.add('active');
                document.getElementById('b-mode-custom-btn').classList.remove('active');
                document.getElementById('b-preset-wrap').style.display = 'block';
                document.getElementById('b-custom-wrap').style.display = 'none';
                isCustomBActive = false;
                updateLayers();
            } else {
                document.getElementById('b-mode-custom-btn').classList.add('active');
                document.getElementById('b-mode-preset-btn').classList.remove('active');
                document.getElementById('b-preset-wrap').style.display = 'none';
                document.getElementById('b-custom-wrap').style.display = 'flex';
                renderCustomStages();
                if (!skipRun) {
                    runCustomPipeline();
                }
            }
        }

        function renderStageSettingsDrawer(stage, idx, mode) {
            if (!stage.openSettings) return '';
            const kw = stage.kwargs || {};

            if (kw._model) {
                return `
                    <div class="kwarg-drawer">
                        <div style="color: #69f0ae; font-weight: bold; margin-bottom: 2px;">🧠 Параметры обученной сети (Read-only):</div>
                        <div class="kwarg-row"><span class="kwarg-label">Архитектура:</span><span>${kw.arch}</span></div>
                        <div class="kwarg-row"><span class="kwarg-label">Признаков:</span><span>${kw.features || kw.base_dim}</span></div>
                        <div class="kwarg-row"><span class="kwarg-label">Файл весов:</span><code>${kw.weights}</code></div>
                        <div style="color: #b0bec5; font-size: 0.66rem; margin-top: 2px;">${kw.info}</div>
                    </div>
                `;
            }

            let controlsHtml = '';
            if ('w' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Размер окна w:</span>
                        <select class="kwarg-input" onchange="updateStageKwarg(${idx}, 'w', parseInt(this.value), '${mode}')">
                            ${[3, 5, 7, 9, 11, 15, 21].map(sz => `<option value="${sz}" ${kw.w === sz ? 'selected' : ''}>${sz}x${sz}</option>`).join('')}
                        </select>
                    </div>
                `;
            }
            if ('window_size' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Окно window_size (нечётный):</span>
                        <input type="number" step="2" min="1" max="51" class="kwarg-input" style="width: 58px;" value="${kw.window_size}" onchange="updateStageKwarg(${idx}, 'window_size', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('win' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Размер окна win (нечётный):</span>
                        <input type="number" step="2" min="1" max="8191" class="kwarg-input" style="width: 68px;" value="${kw.win}" onchange="updateStageKwarg(${idx}, 'win', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('temporal_count' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Число дат (0 — все, кроме ссылки Судьи 2):</span>
                        <input type="number" step="1" min="0" max="64" class="kwarg-input" style="width: 58px;" value="${kw.temporal_count}" onchange="updateStageKwarg(${idx}, 'temporal_count', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('patch_size' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Размер тайла (px):</span>
                        <input type="number" step="1" min="1" max="2048" class="kwarg-input" style="width: 68px;" value="${kw.patch_size}" onchange="updateStageKwarg(${idx}, 'patch_size', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('overlap' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Перекрытие тайлов (px):</span>
                        <input type="number" step="1" min="0" max="${Math.max(0, Number(kw.patch_size) - 1)}" class="kwarg-input" style="width: 68px;" value="${kw.overlap}" onchange="updateStageKwarg(${idx}, 'overlap', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('looks' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Взгляды L (looks):</span>
                        <input type="number" step="0.2" min="0.5" max="64.0" class="kwarg-input" style="width: 58px;" value="${kw.looks}" onchange="updateStageKwarg(${idx}, 'looks', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('radius' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Радиус поиска radius:</span>
                        <input type="number" step="1" min="1" max="10" class="kwarg-input" style="width: 58px;" value="${kw.radius}" onchange="updateStageKwarg(${idx}, 'radius', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('patch_rad' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Радиус патча patch_rad:</span>
                        <input type="number" step="1" min="0" max="5" class="kwarg-input" style="width: 58px;" value="${kw.patch_rad}" onchange="updateStageKwarg(${idx}, 'patch_rad', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('h_param' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Чувствительность h_param:</span>
                        <input type="number" step="0.1" min="0.05" max="50.0" class="kwarg-input" style="width: 64px;" value="${kw.h_param}" onchange="updateStageKwarg(${idx}, 'h_param', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('delta_thresh_db' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Порог изменений Δ (дБ):</span>
                        <input type="number" step="0.2" min="0.1" max="20.0" class="kwarg-input" style="width: 64px;" value="${kw.delta_thresh_db}" onchange="updateStageKwarg(${idx}, 'delta_thresh_db', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('d' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Диаметр ядра d:</span>
                        <input type="number" step="2" min="1" max="25" class="kwarg-input" style="width: 58px;" value="${kw.d}" onchange="updateStageKwarg(${idx}, 'd', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('sigma_color' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Радиометр. σ_color:</span>
                        <input type="number" step="0.02" min="0.01" max="5.0" class="kwarg-input" style="width: 64px;" value="${kw.sigma_color}" onchange="updateStageKwarg(${idx}, 'sigma_color', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('sigma_space' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Пространств. σ_space:</span>
                        <input type="number" step="0.5" min="0.2" max="50.0" class="kwarg-input" style="width: 64px;" value="${kw.sigma_space}" onchange="updateStageKwarg(${idx}, 'sigma_space', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('damping' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Затухание damping:</span>
                        <input type="number" step="0.5" min="0.2" max="15.0" class="kwarg-input" style="width: 58px;" value="${kw.damping}" onchange="updateStageKwarg(${idx}, 'damping', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('sigma_s' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Пространств. σ_s:</span>
                        <input type="number" step="0.5" min="0.5" max="10.0" class="kwarg-input" style="width: 52px;" value="${kw.sigma_s}" onchange="updateStageKwarg(${idx}, 'sigma_s', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('sigma_r' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Радиометрич. σ_r:</span>
                        <input type="number" step="0.01" min="0.01" max="1.0" class="kwarg-input" style="width: 58px;" value="${kw.sigma_r}" onchange="updateStageKwarg(${idx}, 'sigma_r', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('alpha' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Параметр регуляризации α:</span>
                        <input type="number" step="0.05" min="0.005" max="10.0" class="kwarg-input" style="width: 64px;" value="${kw.alpha}" onchange="updateStageKwarg(${idx}, 'alpha', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('lambda_tv' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Вес регуляризации λ_tv:</span>
                        <input type="number" step="0.05" min="0.01" max="20.0" class="kwarg-input" style="width: 64px;" value="${kw.lambda_tv}" onchange="updateStageKwarg(${idx}, 'lambda_tv', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('K' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Итерации решателя K:</span>
                        <input type="number" step="1" min="1" max="100" class="kwarg-input" style="width: 58px;" value="${kw.K}" onchange="updateStageKwarg(${idx}, 'K', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('n_admm' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Итерации ADMM n_admm:</span>
                        <input type="number" step="1" min="1" max="50" class="kwarg-input" style="width: 58px;" value="${kw.n_admm}" onchange="updateStageKwarg(${idx}, 'n_admm', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('n_iter' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Число итераций n_iter:</span>
                        <input type="number" step="1" min="1" max="100" class="kwarg-input" style="width: 58px;" value="${kw.n_iter}" onchange="updateStageKwarg(${idx}, 'n_iter', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('dt' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Шаг диффузии dt:</span>
                        <input type="number" step="0.02" min="0.005" max="0.95" class="kwarg-input" style="width: 64px;" value="${kw.dt}" onchange="updateStageKwarg(${idx}, 'dt', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('max_iter' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Макс. итераций max_iter:</span>
                        <input type="number" step="1" min="1" max="50" class="kwarg-input" style="width: 58px;" value="${kw.max_iter}" onchange="updateStageKwarg(${idx}, 'max_iter', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('tol' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Порог сходимости tol:</span>
                        <input type="number" step="0.0001" min="0.00001" max="0.01" class="kwarg-input" style="width: 72px;" value="${kw.tol}" onchange="updateStageKwarg(${idx}, 'tol', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('alpha_sig' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Уровень значимости Шидака α_sig:</span>
                        <input type="number" step="0.05" min="0.01" max="0.99" class="kwarg-input" style="width: 64px;" value="${kw.alpha_sig}" onchange="updateStageKwarg(${idx}, 'alpha_sig', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('dist_type' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Расхождение Гамма dist_type:</span>
                        <select class="kwarg-input" onchange="updateStageKwarg(${idx}, 'dist_type', this.value, '${mode}')">
                            <option value="hellinger" ${kw.dist_type === 'hellinger' ? 'selected' : ''}>Hellinger S_H</option>
                            <option value="kl" ${kw.dist_type === 'kl' ? 'selected' : ''}>Kullback-Leibler S_KL</option>
                        </select>
                    </div>
                `;
            }
            if ('gamma_damp' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Затухание телеграфа γ:</span>
                        <input type="number" step="0.5" min="0.0" max="20.0" class="kwarg-input" style="width: 64px;" value="${kw.gamma_damp}" onchange="updateStageKwarg(${idx}, 'gamma_damp', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('nu' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Степень индикатора яркости ν:</span>
                        <input type="number" step="0.25" min="0.5" max="6.0" class="kwarg-input" style="width: 64px;" value="${kw.nu}" onchange="updateStageKwarg(${idx}, 'nu', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('edge_k' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Порог границ edge_k:</span>
                        <input type="number" step="0.02" min="0.01" max="5.0" class="kwarg-input" style="width: 64px;" value="${kw.edge_k}" onchange="updateStageKwarg(${idx}, 'edge_k', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('alpha_ai' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Баланс L1-αL2 (alpha_ai):</span>
                        <input type="number" step="0.05" min="0.0" max="0.99" class="kwarg-input" style="width: 64px;" value="${kw.alpha_ai}" onchange="updateStageKwarg(${idx}, 'alpha_ai', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('k_sim' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Похожих патчей k_sim:</span>
                        <input type="number" step="2" min="2" max="48" class="kwarg-input" style="width: 58px;" value="${kw.k_sim}" onchange="updateStageKwarg(${idx}, 'k_sim', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('alpha_split' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Beta-расщепление GR2R α:</span>
                        <input type="number" step="0.05" min="0.0" max="0.45" class="kwarg-input" style="width: 64px;" value="${kw.alpha_split}" onchange="updateStageKwarg(${idx}, 'alpha_split', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('mc_samples' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Монте-Карло прогонов MC:</span>
                        <input type="number" step="1" min="1" max="16" class="kwarg-input" style="width: 58px;" value="${kw.mc_samples}" onchange="updateStageKwarg(${idx}, 'mc_samples', parseInt(this.value), '${mode}')">
                    </div>
                `;
            }
            if ('blend_super' in kw) {
                controlsHtml += `
                    <div class="kwarg-row">
                        <span class="kwarg-label">Сглаживание суперизображения:</span>
                        <input type="number" step="0.05" min="0.0" max="1.0" class="kwarg-input" style="width: 64px;" value="${kw.blend_super}" onchange="updateStageKwarg(${idx}, 'blend_super', parseFloat(this.value), '${mode}')">
                    </div>
                `;
            }

            return `
                <div class="kwarg-drawer">
                    <div style="color: #69f0ae; font-weight: bold; margin-bottom: 2px;">⚙️ Настраиваемые параметры оператора:</div>
                    ${controlsHtml}
                </div>
            `;
        }

        function updateStageKwarg(idx, key, val, mode) {
            const stages = mode === 'gis' ? customStages : benchCustomStages;
            const stage = stages[idx];
            if (!stage || !stage.kwargs) return;
            if (key === 'dist_type') {
                stage.kwargs[key] = (String(val).toLowerCase() === 'kl') ? 'kl' : 'hellinger';
                if (mode === 'gis') renderCustomStages();
                else renderBenchCustomStages();
                return;
            }
            if (!Number.isFinite(Number(val))) return;
            const intKeys = new Set(['w', 'window_size', 'win', 'temporal_count', 'patch_size', 'overlap', 'radius', 'patch_rad', 'd', 'K', 'n_admm', 'n_iter', 'max_iter', 'k_sim', 'mc_samples']);
            let nextValue = intKeys.has(key) ? Math.trunc(Number(val)) : Number(val);
            if (key === 'win') nextValue = Math.max(1, Math.min(8191, Math.round((nextValue - 1) / 2) * 2 + 1));
            if (key === 'window_size') nextValue = Math.max(1, Math.min(51, Math.round((nextValue - 1) / 2) * 2 + 1));
            if (key === 'd') nextValue = Math.max(1, Math.min(25, Math.round((nextValue - 1) / 2) * 2 + 1));
            if (key === 'temporal_count') nextValue = Math.max(0, Math.min(64, nextValue));
            if (key === 'patch_size') {
                nextValue = Math.max(1, Math.min(2048, nextValue));
                stage.kwargs.overlap = Math.min(Number(stage.kwargs.overlap) || 0, nextValue - 1);
            }
            if (key === 'overlap') nextValue = Math.max(0, Math.min(Number(stage.kwargs.patch_size) - 1, nextValue));
            if (key === 'radius') nextValue = Math.max(1, Math.min(16, nextValue));
            if (key === 'patch_rad') nextValue = Math.max(0, Math.min(5, nextValue));
            if (key === 'K' || key === 'n_iter' || key === 'max_iter') nextValue = Math.max(1, Math.min(100, nextValue));
            if (key === 'n_admm') nextValue = Math.max(1, Math.min(50, nextValue));
            if (key === 'k_sim') nextValue = Math.max(2, Math.min(48, nextValue));
            if (key === 'mc_samples') nextValue = Math.max(1, Math.min(16, nextValue));
            if (key === 'looks') nextValue = Math.max(0.5, Math.min(64.0, nextValue));
            if (key === 'h_param') nextValue = Math.max(0.05, Math.min(50.0, nextValue));
            if (key === 'alpha') nextValue = Math.max(0.005, Math.min(10.0, nextValue));
            if (key === 'alpha_sig') nextValue = Math.max(0.01, Math.min(0.99, nextValue));
            if (key === 'alpha_ai') nextValue = Math.max(0.0, Math.min(0.99, nextValue));
            if (key === 'alpha_split') nextValue = Math.max(0.0, Math.min(0.45, nextValue));
            if (key === 'blend_super') nextValue = Math.max(0.0, Math.min(1.0, nextValue));
            if (key === 'gamma_damp') nextValue = Math.max(0.0, Math.min(20.0, nextValue));
            if (key === 'nu') nextValue = Math.max(0.5, Math.min(6.0, nextValue));
            if (key === 'edge_k') nextValue = Math.max(0.01, Math.min(5.0, nextValue));
            if (key === 'lambda_tv') nextValue = Math.max(0.01, Math.min(20.0, nextValue));
            if (key === 'dt') nextValue = Math.max(0.005, Math.min(0.95, nextValue));
            if (key === 'sigma_color') nextValue = Math.max(0.01, Math.min(5.0, nextValue));
            if (key === 'sigma_space') nextValue = Math.max(0.2, Math.min(50.0, nextValue));
            if (key === 'delta_thresh_db') nextValue = Math.max(0.1, Math.min(20.0, nextValue));
            stage.kwargs[key] = nextValue;
            if (mode === 'gis') renderCustomStages();
            else renderBenchCustomStages();
        }

        function toggleCustomStageSettings(idx) {
            if (customStages[idx]) {
                customStages[idx].openSettings = !customStages[idx].openSettings;
                renderCustomStages();
            }
        }

        function toggleBenchCustomStageSettings(idx) {
            if (benchCustomStages[idx]) {
                benchCustomStages[idx].openSettings = !benchCustomStages[idx].openSettings;
                renderBenchCustomStages();
            }
        }

        function updateCustomStageOp(idx, op) {
            customStages[idx] = {
                op,
                kwargs: getDefaultKwargs(op),
                openSettings: customStages[idx].openSettings
            };
            renderCustomStages();
        }

        function updateBenchCustomStageOp(idx, op) {
            benchCustomStages[idx] = {
                op,
                kwargs: getDefaultKwargs(op),
                openSettings: benchCustomStages[idx].openSettings
            };
            renderBenchCustomStages();
        }

        function getBestAblationRecord(op) {
            const list = (window.ABLATION_BEST && Array.isArray(window.ABLATION_BEST.methods)) ? window.ABLATION_BEST.methods : [];
            const fid = canonicalOp(op).toLowerCase();
            return list.find(m => String(m.filter_id || '').toLowerCase() === fid) || null;
        }

        function applyBestStageKwargs(idx, mode) {
            const stages = mode === 'gis' ? customStages : benchCustomStages;
            const stage = stages[idx];
            if (!stage) return;
            const rec = getBestAblationRecord(stage.op);
            let parsed = null;
            if (rec && rec.best_kwargs_json) {
                try {
                    parsed = JSON.parse(rec.best_kwargs_json);
                } catch (e) {
                    parsed = null;
                }
            }
            stage.kwargs = parsed ? { ...parsed } : getDefaultKwargs(stage.op);
            stage.openSettings = true;
            if (mode === 'gis') {
                renderCustomStages();
            } else {
                renderBenchCustomStages();
            }
        }

        function renderCustomStages() {
            const container = document.getElementById('custom-stages-list');
            container.innerHTML = customStages.map((stage, idx) => `
                <div class="stage-box">
                    <div class="stage-row">
                        <span class="stage-label">Шаг ${idx + 1}:</span>
                        <select class="stage-select" onchange="updateCustomStageOp(${idx}, this.value)">
                            ${FILTER_OPTIONS.map(opt => `<option value="${opt.id}" ${opt.id === stage.op ? 'selected' : ''}>${opt.name}</option>`).join('')}
                        </select>
                        <button class="stage-settings-btn" title="Подставить лучшие kwargs из абляции" onclick="applyBestStageKwargs(${idx}, 'gis')">🏆</button>
                        <button class="stage-settings-btn ${stage.openSettings ? 'active' : ''}" title="Настройки kwargs" onclick="toggleCustomStageSettings(${idx})">⚙️</button>
                        <button class="stage-del-btn" onclick="removeCustomStage(${idx})">✕</button>
                    </div>
                    ${renderStageSettingsDrawer(stage, idx, 'gis')}
                </div>
            `).join('');
        }

        function addCustomStage() {
            customStages.push(normalizeStage("BIL"));
            renderCustomStages();
        }

        function removeCustomStage(idx) {
            if (customStages.length <= 1) return;
            customStages.splice(idx, 1);
            renderCustomStages();
        }

        function clearCustomStages() {
            customStages = [normalizeStage("FTV")];
            renderCustomStages();
        }

        function applyPreset(stages) {
            customStages = stages.map(s => normalizeStage(s));
            renderCustomStages();
            runCustomPipeline();
        }

        function setBenchBMode(mode) {
            benchBMode = mode;
            if (mode === 'preset') {
                document.getElementById('bench-b-mode-preset-btn').classList.add('active');
                document.getElementById('bench-b-mode-custom-btn').classList.remove('active');
                document.getElementById('bench-b-preset-wrap').style.display = 'block';
                document.getElementById('bench-b-custom-wrap').style.display = 'none';
                isBenchCustomBActive = false;
                renderBenchImages();
            } else {
                document.getElementById('bench-b-mode-custom-btn').classList.add('active');
                document.getElementById('bench-b-mode-preset-btn').classList.remove('active');
                document.getElementById('bench-b-preset-wrap').style.display = 'none';
                document.getElementById('bench-b-custom-wrap').style.display = 'flex';
                renderBenchCustomStages();
                runBenchCustomPipeline();
            }
        }

        function renderBenchCustomStages() {
            const container = document.getElementById('bench-custom-stages-list');
            container.innerHTML = benchCustomStages.map((stage, idx) => `
                <div class="stage-box">
                    <div class="stage-row">
                        <span class="stage-label">Шаг ${idx + 1}:</span>
                        <select class="stage-select" onchange="updateBenchCustomStageOp(${idx}, this.value)">
                            ${FILTER_OPTIONS.map(opt => `<option value="${opt.id}" ${opt.id === stage.op ? 'selected' : ''}>${opt.name}</option>`).join('')}
                        </select>
                        <button class="stage-settings-btn" title="Подставить лучшие kwargs из абляции" onclick="applyBestStageKwargs(${idx}, 'bench')">🏆</button>
                        <button class="stage-settings-btn ${stage.openSettings ? 'active' : ''}" title="Настройки kwargs" onclick="toggleBenchCustomStageSettings(${idx})">⚙️</button>
                        <button class="stage-del-btn" onclick="removeBenchCustomStage(${idx})">✕</button>
                    </div>
                    ${renderStageSettingsDrawer(stage, idx, 'bench')}
                </div>
            `).join('');
        }

        function addBenchCustomStage() {
            benchCustomStages.push(normalizeStage("BIL"));
            renderBenchCustomStages();
        }

        function removeBenchCustomStage(idx) {
            if (benchCustomStages.length <= 1) return;
            benchCustomStages.splice(idx, 1);
            renderBenchCustomStages();
        }

        function clearBenchCustomStages() {
            benchCustomStages = [normalizeStage("BIL")];
            renderBenchCustomStages();
        }

        function applyBenchPreset(stages) {
            benchCustomStages = stages.map(s => normalizeStage(s));
            renderBenchCustomStages();
            runBenchCustomPipeline();
        }

        // =========================================================================
        // DUAL EXECUTION ENGINE: GPU SERVER WITH JS CLIENT FALLBACK
        // =========================================================================
        async function runCustomPipeline() {
            const statusBox = document.getElementById('custom-status-box');
            const statusText = document.getElementById('custom-status-text');
            const statusBackend = document.getElementById('custom-status-backend');
            const btn = document.getElementById('run-custom-btn');

            const stageNames = customStages.map(s => s.op).join(' → ');
            statusBox.style.display = 'block';
            statusText.innerText = `⏳ Вычисление каскада: ${stageNames}...`;
            statusBackend.innerText = "Подключение к аппаратному ядру NVIDIA RTX 3080...";
            btn.disabled = true;

            const reqBody = {
                mode: "gis",
                target_id: currentQuad,
                season: currentSeason,
                stages: customStages.map(s => ({ op: s.op, kwargs: s.kwargs })),
                layer: currentLayer
            };

            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 120000);

            try {
                const apiBase = window.location.protocol.startsWith('http') ? window.location.origin : 'http://localhost:8080';
                const res = await fetch(`${apiBase}/api/pipeline`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(reqBody),
                    signal: controller.signal
                });
                clearTimeout(timeoutId);
                if (!res.ok) throw new Error("HTTP " + res.status);
                const data = await res.json();
                if (data.status !== 'ok') throw new Error(data.message || "Ошибка вычисления");
                if (data.target_id && data.target_id !== currentQuad) {
                    console.warn("[SAR] Игнорирование ответа для устаревшего полигона:", data.target_id);
                    return;
                }

                customBImageUrl = data.img;
                customBMetrics = data.metrics;
                isCustomBActive = true;

                statusText.innerText = `✓ Вычислено за ${data.compute_time_ms} мс`;
                statusBackend.innerText = `Вычислитель: NVIDIA GeForce RTX 3080 (CUDA) | Каскад: ${stageNames}`;
                updateLayers();
            } catch (err) {
                console.warn("[SAR] Сервер localhost:8080 недоступен:", err);
                const clientOnly = ["BOXCAR", "MEDIAN", "LEE", "ENHANCED_LEE", "KUAN", "BILATERAL"];
                const requiresServer = customStages.some(s => {
                    const op = canonicalOp(typeof s === 'string' ? s : (s && s.op ? s.op : ''));
                    return !clientOnly.includes(op);
                });

                if (requiresServer) {
                    statusText.innerText = `❌ Сервер sar_server.py не запущен`;
                    statusBackend.innerHTML = `<span style="color:#ff5252; font-weight: bold;">Ошибка:</span> Алгоритм <b>${stageNames}</b> требует Python/PyTorch бэкенд на GPU.<br>Запустите сервер в терминале: <code>python "HTML Визуализация/код/sar_server.py"</code>`;
                    return;
                }

                statusText.innerText = `⏳ Выполнение в браузере (JS Canvas)...`;
                statusBackend.innerText = "Клиентский пространственный фильтр (Canvas)";

                try {
                    const jsRes = await executeClientSidePipeline(customStages, currentQuad, currentLayer);
                    customBImageUrl = jsRes.img;
                    customBMetrics = jsRes.metrics;
                    isCustomBActive = true;
                    statusText.innerText = `✓ Вычислено в браузере за ${jsRes.timeMs} мс`;
                    statusBackend.innerText = `Движок: JS Canvas (локальный) | Каскад: ${stageNames}`;
                    updateLayers();
                } catch (clientErr) {
                    statusText.innerText = `❌ Ошибка: ${clientErr.message}`;
                    statusBackend.innerText = "Запустите 'python sar_server.py' для полной аппаратной поддержки.";
                }
            } finally {
                btn.disabled = false;
            }
        }

        async function runBenchCustomPipeline() {
            const statusBox = document.getElementById('bench-custom-status-box');
            const statusText = document.getElementById('bench-custom-status-text');
            const statusBackend = document.getElementById('bench-custom-status-backend');
            const btn = document.getElementById('bench-run-custom-btn');

            const stageNames = benchCustomStages.map(s => s.op).join(' → ');
            statusBox.style.display = 'block';
            statusText.innerText = `⏳ Вычисление каскада: ${stageNames}...`;
            statusBackend.innerText = "Подключение к аппаратному ядру NVIDIA RTX 3080...";
            btn.disabled = true;

            const reqBody = {
                mode: "bench",
                target_id: currentBenchId,
                stages: benchCustomStages.map(s => ({ op: s.op, kwargs: s.kwargs }))
            };

            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 120000);

            try {
                const apiBase = window.location.protocol.startsWith('http') ? window.location.origin : 'http://localhost:8080';
                const res = await fetch(`${apiBase}/api/pipeline`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(reqBody),
                    signal: controller.signal
                });
                clearTimeout(timeoutId);
                if (!res.ok) throw new Error("HTTP " + res.status);
                const data = await res.json();
                if (data.status !== 'ok') throw new Error(data.message || "Ошибка вычисления");
                if (data.target_id && data.target_id !== currentBenchId) {
                    console.warn("[SAR] Игнорирование ответа для устаревшего эталона:", data.target_id);
                    return;
                }

                benchCustomBImageUrl = data.img;
                benchCustomBMetrics = data.metrics;
                isBenchCustomBActive = true;

                statusText.innerText = `✓ Вычислено за ${data.compute_time_ms} мс`;
                statusBackend.innerText = `Вычислитель: NVIDIA GeForce RTX 3080 (CUDA) | Каскад: ${stageNames}`;
                renderBenchImages();
            } catch (err) {
                console.warn("[SAR] Сервер localhost:8080 недоступен:", err);
                const clientOnly = ["BOXCAR", "MEDIAN", "LEE", "ENHANCED_LEE", "KUAN", "BILATERAL"];
                const requiresServer = benchCustomStages.some(s => {
                    const op = canonicalOp(typeof s === 'string' ? s : (s && s.op ? s.op : ''));
                    return !clientOnly.includes(op);
                });

                if (requiresServer) {
                    statusText.innerText = `❌ Сервер sar_server.py не запущен`;
                    statusBackend.innerHTML = `<span style="color:#ff5252; font-weight: bold;">Ошибка:</span> Алгоритм <b>${stageNames}</b> требует Python/PyTorch бэкенд на GPU.<br>Запустите сервер в терминале: <code>python "HTML Визуализация/код/sar_server.py"</code>`;
                    return;
                }

                statusText.innerText = `⏳ Выполнение в браузере (JS Canvas)...`;
                statusBackend.innerText = "Клиентский пространственный фильтр (Canvas)";

                try {
                    const jsRes = await executeClientSideBenchPipeline(benchCustomStages, currentBenchId);
                    benchCustomBImageUrl = jsRes.img;
                    benchCustomBMetrics = jsRes.metrics;
                    isBenchCustomBActive = true;
                    statusText.innerText = `✓ Вычислено в браузере за ${jsRes.timeMs} мс`;
                    statusBackend.innerText = `Движок: JS Canvas (локальный) | Каскад: ${stageNames}`;
                    renderBenchImages();
                } catch (clientErr) {
                    statusText.innerText = `❌ Ошибка: ${clientErr.message}`;
                    statusBackend.innerText = "Запустите 'python sar_server.py' для полной аппаратной поддержки.";
                }
            } finally {
                btn.disabled = false;
            }
        }

        // =========================================================================
        // CLIENT-SIDE JAVASCRIPT FILTERING & METRICS ENGINE
        // =========================================================================
        function filterBoxcarJS(arr, W, H, w) {
            const rad = Math.floor(w / 2);
            const out = new Float32Array(W * H);
            for (let y = 0; y < H; y++) {
                const y0 = Math.max(0, y - rad), y1 = Math.min(H - 1, y + rad);
                for (let x = 0; x < W; x++) {
                    const x0 = Math.max(0, x - rad), x1 = Math.min(W - 1, x + rad);
                    let sum = 0, cnt = 0;
                    for (let py = y0; py <= y1; py++) {
                        const row = py * W;
                        for (let px = x0; px <= x1; px++) { sum += arr[row + px]; cnt++; }
                    }
                    out[y * W + x] = sum / cnt;
                }
            }
            return out;
        }

        function filterMedianJS(arr, W, H, w) {
            const rad = Math.floor(w / 2);
            const out = new Float32Array(W * H);
            const buf = new Float32Array(w * w);
            for (let y = 0; y < H; y++) {
                const y0 = Math.max(0, y - rad), y1 = Math.min(H - 1, y + rad);
                for (let x = 0; x < W; x++) {
                    const x0 = Math.max(0, x - rad), x1 = Math.min(W - 1, x + rad);
                    let cnt = 0;
                    for (let py = y0; py <= y1; py++) {
                        const row = py * W;
                        for (let px = x0; px <= x1; px++) { buf[cnt++] = arr[row + px]; }
                    }
                    buf.subarray(0, cnt).sort();
                    out[y * W + x] = buf[Math.floor(cnt / 2)];
                }
            }
            return out;
        }

        function filterLeeJS(arr, W, H, w, looks = 4.4) {
            const rad = Math.floor(w / 2);
            const cu_sq = 1.0 / looks;
            const out = new Float32Array(W * H);
            for (let y = 0; y < H; y++) {
                const y0 = Math.max(0, y - rad), y1 = Math.min(H - 1, y + rad);
                for (let x = 0; x < W; x++) {
                    const x0 = Math.max(0, x - rad), x1 = Math.min(W - 1, x + rad);
                    let sum = 0, sumSq = 0, cnt = 0;
                    for (let py = y0; py <= y1; py++) {
                        const row = py * W;
                        for (let px = x0; px <= x1; px++) {
                            const val = arr[row + px];
                            sum += val; sumSq += val * val; cnt++;
                        }
                    }
                    const mu = sum / cnt;
                    const variance = Math.max(0, sumSq / cnt - mu * mu);
                    const ci_sq = variance / (mu * mu + 1e-10);
                    let weight = 1.0 - (cu_sq / (ci_sq + 1e-10));
                    weight = Math.max(0.0, Math.min(1.0, weight));
                    out[y * W + x] = mu + weight * (arr[y * W + x] - mu);
                }
            }
            return out;
        }

        function filterBilateralJS(arr, W, H, w = 5, sigma_s = 2.0, sigma_r = 0.15) {
            const rad = Math.floor(w / 2);
            const out = new Float32Array(W * H);
            const spatial_weights = new Float32Array(w * w);
            for (let dy = -rad; dy <= rad; dy++) {
                for (let dx = -rad; dx <= rad; dx++) {
                    spatial_weights[(dy + rad) * w + (dx + rad)] = Math.exp(-(dx * dx + dy * dy) / (2.0 * sigma_s * sigma_s));
                }
            }
            for (let y = 0; y < H; y++) {
                const y0 = Math.max(0, y - rad), y1 = Math.min(H - 1, y + rad);
                for (let x = 0; x < W; x++) {
                    const x0 = Math.max(0, x - rad), x1 = Math.min(W - 1, x + rad);
                    const centerVal = arr[y * W + x];
                    let weightSum = 0, valSum = 0;
                    for (let py = y0; py <= y1; py++) {
                        const dy = py - y;
                        const row = py * W;
                        for (let px = x0; px <= x1; px++) {
                            const dx = px - x;
                            const val = arr[row + px];
                            const sw = spatial_weights[(dy + rad) * w + (dx + rad)];
                            const rw = Math.exp(-((val - centerVal) * (val - centerVal)) / (2.0 * sigma_r * sigma_r));
                            const w_tot = sw * rw;
                            weightSum += w_tot;
                            valSum += w_tot * val;
                        }
                    }
                    out[y * W + x] = weightSum > 0 ? valSum / weightSum : centerVal;
                }
            }
            return out;
        }

        function computeClientMetrics(raw, filt, gt, W, H, looks = 4.4) {
            let sumF = 0, sumF2 = 0;
            const N = W * H;
            for (let i = 0; i < N; i++) {
                sumF += filt[i];
                sumF2 += filt[i] * filt[i];
            }
            const muF = sumF / N;
            const varF = Math.max(1e-12, sumF2 / N - muF * muF);
            const enl = (muF * muF) / varF;

            let sumRatio = 0, sumRatio2 = 0;
            for (let i = 0; i < N; i++) {
                const r = raw[i] / Math.max(1e-6, filt[i]);
                sumRatio += r;
                sumRatio2 += r * r;
            }
            const muR = sumRatio / N;
            const varR = Math.max(0, sumRatio2 / N - muR * muR);

            let biasDb = 0;
            let sumRaw = 0;
            for (let i = 0; i < N; i++) sumRaw += raw[i];
            const muRaw = sumRaw / N;
            biasDb = 10.0 * Math.log10(Math.max(1e-6, muF) / Math.max(1e-6, muRaw));

            let psnr = null, ssim = null;
            if (gt && gt.length === N) {
                let mse = 0, maxG = -1e9, minG = 1e9;
                for (let i = 0; i < N; i++) {
                    const gDb = 10.0 * Math.log10(Math.max(1e-6, gt[i]));
                    const fDb = 10.0 * Math.log10(Math.max(1e-6, filt[i]));
                    const diff = gDb - fDb;
                    mse += diff * diff;
                    if (gDb > maxG) maxG = gDb;
                    if (gDb < minG) minG = gDb;
                }
                mse /= N;
                const dr = maxG - minG;
                psnr = mse > 0 ? 10.0 * Math.log10((dr * dr) / (mse + 1e-9)) : 99.9;
            }

            // Расчет EPI (Edge Preservation Index) через градиенты Собеля
            let gradRaw = 0, gradFilt = 0;
            for (let y = 1; y < H - 1; y++) {
                for (let x = 1; x < W - 1; x++) {
                    const gxR = (-raw[(y-1)*W + (x-1)] + raw[(y-1)*W + (x+1)]
                                 -2*raw[y*W + (x-1)]   + 2*raw[y*W + (x+1)]
                                 -raw[(y+1)*W + (x-1)] + raw[(y+1)*W + (x+1)]);
                    const gyR = (-raw[(y-1)*W + (x-1)] - 2*raw[(y-1)*W + x] - raw[(y-1)*W + (x+1)]
                                 +raw[(y+1)*W + (x-1)] + 2*raw[(y+1)*W + x] + raw[(y+1)*W + (x+1)]);
                    gradRaw += Math.abs(gxR) + Math.abs(gyR);

                    const gxF = (-filt[(y-1)*W + (x-1)] + filt[(y-1)*W + (x+1)]
                                 -2*filt[y*W + (x-1)]   + 2*filt[y*W + (x+1)]
                                 -filt[(y+1)*W + (x-1)] + filt[(y+1)*W + (x+1)]);
                    const gyF = (-filt[(y-1)*W + (x-1)] - 2*filt[(y-1)*W + x] - filt[(y-1)*W + (x+1)]
                                 +filt[(y+1)*W + (x-1)] + 2*filt[(y+1)*W + x] + filt[(y+1)*W + (x+1)]);
                    gradFilt += Math.abs(gxF) + Math.abs(gyF);
                }
            }
            const epi = gradRaw > 1e-8 ? (gradFilt / gradRaw) : 1.0;

            return {
                enl: Math.round(enl * 100) / 100,
                epi: Math.round(epi * 1000) / 1000,
                bias_db: Math.round(biasDb * 1000) / 1000,
                ratio_mean: Math.round(muR * 1000) / 1000,
                ratio_var: Math.round(varR * 1000) / 1000,
                psnr: psnr !== null ? Math.round(psnr * 10) / 10 : null,
                ssim: ssim !== null ? Math.round(ssim * 1000) / 1000 : null
            };
        }

        async function executeClientSideBenchPipeline(stages, benchId) {
            const t0 = performance.now();
            const b = DATA._benchmarks.find(item => item.id === benchId) || DATA._benchmarks[0];
            const rawImg = document.getElementById('bench-img-a');
            const W = 256, H = 256;
            const canvas = document.createElement('canvas');
            canvas.width = W; canvas.height = H;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(rawImg, 0, 0, W, H);
            const imgData = ctx.getImageData(0, 0, W, H);
            const rawLin = new Float32Array(W * H);
            for (let i = 0; i < W * H; i++) rawLin[i] = imgData.data[i * 4] / 255.0;

            let curr = new Float32Array(rawLin);
            for (const s of stages) {
                const op = canonicalOp(typeof s === 'string' ? s : (s && s.op ? s.op : ''));
                const kw = (typeof s === 'object' && s && s.kwargs) ? s.kwargs : {};
                const w = parseInt(kw.w || 5, 10);
                if (op === "BOXCAR") curr = filterBoxcarJS(curr, W, H, w);
                else if (op === "MEDIAN") curr = filterMedianJS(curr, W, H, w);
                else if (op === "LEE" || op === "ENHANCED_LEE" || op === "KUAN") curr = filterLeeJS(curr, W, H, w);
                else if (op === "BILATERAL") curr = filterBilateralJS(curr, W, H, w, 2.0, 0.12);
                else {
                    throw new Error(`Алгоритм '${op}' требует выполнения на сервере sar_server.py (PyTorch/GPU).`);
                }
            }

            for (let i = 0; i < W * H; i++) {
                const v = Math.min(255, Math.max(0, Math.round(curr[i] * 255.0)));
                imgData.data[i * 4] = v;
                imgData.data[i * 4 + 1] = v;
                imgData.data[i * 4 + 2] = v;
                imgData.data[i * 4 + 3] = 255;
            }
            ctx.putImageData(imgData, 0, 0);
            const outB64 = canvas.toDataURL('image/png');
            const metrics = computeClientMetrics(rawLin, curr, null, W, H);
            const elapsed = Math.round(performance.now() - t0);
            return { img: outB64, metrics, timeMs: elapsed };
        }

        async function executeClientSidePipeline(stages, quadKey, layer) {
            const t0 = performance.now();
            const q = DATA[quadKey];
            const currentPipelines = (q.seasons && q.seasons[currentSeason]) ? q.seasons[currentSeason] : q.pipelines;
            const rawPipe = currentPipelines['raw'] || q.pipelines['raw'];
            const rawUrl = rawPipe.layers[layer] || rawPipe.layers['rgb'] || rawPipe.layers['vv'];
            const img = new Image();
            img.crossOrigin = "anonymous";
            await new Promise((res, rej) => {
                img.onload = res;
                img.onerror = rej;
                img.src = rawUrl;
            });
            const W = img.naturalWidth || 256, H = img.naturalHeight || 256;
            const canvas = document.createElement('canvas');
            canvas.width = W; canvas.height = H;
            const ctx = canvas.getContext('2d');
            ctx.drawImage(img, 0, 0, W, H);
            const imgData = ctx.getImageData(0, 0, W, H);

            if (layer === 'rgb') {
                const chR = new Float32Array(W * H);
                const chG = new Float32Array(W * H);
                const chB = new Float32Array(W * H);
                for (let i = 0; i < W * H; i++) {
                    chR[i] = imgData.data[i * 4] / 255.0;
                    chG[i] = imgData.data[i * 4 + 1] / 255.0;
                    chB[i] = imgData.data[i * 4 + 2] / 255.0;
                }
                let curR = new Float32Array(chR);
                let curG = new Float32Array(chG);
                let curB = new Float32Array(chB);
                for (const s of stages) {
                    const op = canonicalOp(typeof s === 'string' ? s : (s && s.op ? s.op : ''));
                    const kw = (typeof s === 'object' && s && s.kwargs) ? s.kwargs : {};
                    const w = parseInt(kw.w || 5, 10);
                    if (op === "BOXCAR") {
                        curR = filterBoxcarJS(curR, W, H, w); curG = filterBoxcarJS(curG, W, H, w); curB = filterBoxcarJS(curB, W, H, w);
                    } else if (op === "MEDIAN") {
                        curR = filterMedianJS(curR, W, H, w); curG = filterMedianJS(curG, W, H, w); curB = filterMedianJS(curB, W, H, w);
                    } else if (op === "LEE" || op === "ENHANCED_LEE" || op === "KUAN") {
                        curR = filterLeeJS(curR, W, H, w); curG = filterLeeJS(curG, W, H, w); curB = filterLeeJS(curB, W, H, w);
                    } else if (op === "BILATERAL") {
                        curR = filterBilateralJS(curR, W, H, w, 2.0, 0.15);
                        curG = filterBilateralJS(curG, W, H, w, 2.0, 0.15);
                        curB = filterBilateralJS(curB, W, H, w, 2.0, 0.15);
                    } else {
                        throw new Error(`Алгоритм '${op}' требует выполнения на сервере sar_server.py (PyTorch/GPU).`);
                    }
                }
                for (let i = 0; i < W * H; i++) {
                    imgData.data[i * 4] = Math.min(255, Math.max(0, Math.round(curR[i] * 255.0)));
                    imgData.data[i * 4 + 1] = Math.min(255, Math.max(0, Math.round(curG[i] * 255.0)));
                    imgData.data[i * 4 + 2] = Math.min(255, Math.max(0, Math.round(curB[i] * 255.0)));
                    imgData.data[i * 4 + 3] = 255;
                }
                ctx.putImageData(imgData, 0, 0);
                const metrics = computeClientMetrics(chR, curR, null, W, H);
                return { img: canvas.toDataURL('image/png'), metrics, timeMs: Math.round(performance.now() - t0) };
            } else {
                const gray = new Float32Array(W * H);
                for (let i = 0; i < W * H; i++) {
                    gray[i] = (imgData.data[i * 4] * 0.299 + imgData.data[i * 4 + 1] * 0.587 + imgData.data[i * 4 + 2] * 0.114) / 255.0;
                }
                let curr = new Float32Array(gray);
                for (const s of stages) {
                    const op = canonicalOp(typeof s === 'string' ? s : (s && s.op ? s.op : ''));
                    const kw = (typeof s === 'object' && s && s.kwargs) ? s.kwargs : {};
                    const w = parseInt(kw.w || 5, 10);
                    if (op === "BOXCAR") curr = filterBoxcarJS(curr, W, H, w);
                    else if (op === "MEDIAN") curr = filterMedianJS(curr, W, H, w);
                    else if (op === "LEE" || op === "ENHANCED_LEE" || op === "KUAN") curr = filterLeeJS(curr, W, H, w);
                    else if (op === "BILATERAL") curr = filterBilateralJS(curr, W, H, w, 2.0, 0.15);
                    else {
                        throw new Error(`Алгоритм '${op}' требует выполнения на сервере sar_server.py (PyTorch/GPU).`);
                    }
                }
                for (let i = 0; i < W * H; i++) {
                    const v = Math.min(255, Math.max(0, Math.round(curr[i] * 255.0)));
                    imgData.data[i * 4] = v;
                    imgData.data[i * 4 + 1] = v;
                    imgData.data[i * 4 + 2] = v;
                    imgData.data[i * 4 + 3] = 255;
                }
                ctx.putImageData(imgData, 0, 0);
                const metrics = computeClientMetrics(gray, curr, null, W, H);
                return { img: canvas.toDataURL('image/png'), metrics, timeMs: Math.round(performance.now() - t0) };
            }
        }

        // =========================================================================
        // LAYER UPDATING & SYNCHRONIZATION
        // =========================================================================

        async function onSeasonChange(newSeason) {
            currentSeason = newSeason;
            // Сбрасываем кастомный слой B, чтобы не накладывать кэш предыдущего сезона на новый сезон
            isCustomBActive = false;
            customBImageUrl = null;
            customBMetrics = null;
            updateBasemapTileLayer();
            if (currentMode === 'gis') {
                populatePipeSelects();
                updateLayers();
            }
        }

        async function updateSeasonalLayers() {
            updateLayers();
        }

        function getPipeLayerUrl(pipe, layer) {
            if (!pipe) return '';
            if (layer === 'point_targets') {
                const q = DATA[currentQuad];
                const s = (q && q.seasons && q.seasons[currentSeason]) ? q.seasons[currentSeason] : null;
                if (s && s._point_targets) return s._point_targets;
            }
            if (pipe.layers) {
                if (pipe.layers[layer]) return pipe.layers[layer];
                if (pipe.layers['rgb']) return pipe.layers['rgb'];
                if (pipe.layers['vv']) return pipe.layers['vv'];
                if (pipe.layers['vh']) return pipe.layers['vh'];
            }
            return '';
        }

        function updateLayers() {
            const q = DATA[currentQuad];
            const currentPipelines = (q.seasons && q.seasons[currentSeason]) ? q.seasons[currentSeason] : q.pipelines;
            const pipeA = currentPipelines[currentPipeA] || currentPipelines[Object.keys(currentPipelines)[0]];

            let urlA = getPipeLayerUrl(pipeA, currentLayer);

            let urlB = "";
            let labelB = "";

            const pipeB = currentPipelines[currentPipeB] || currentPipelines[Object.keys(currentPipelines)[0]];
            if (isCustomBActive && customBImageUrl) {
                urlB = customBImageUrl;
                labelB = (bMode === 'custom') ? ("Каскад: " + customStages.map(s => s.op).join(' → ')) : (pipeB.name.includes('.') ? pipeB.name.split('.').slice(1).join('.').trim() : pipeB.name);
            } else {
                urlB = getPipeLayerUrl(pipeB, currentLayer);
                labelB = pipeB.name.includes('.') ? pipeB.name.split('.').slice(1).join('.').trim() : pipeB.name;
            }

            if (overlayA) map.removeLayer(overlayA);
            if (overlayB) map.removeLayer(overlayB);

            overlayB = L.imageOverlay(urlB, q.bounds, { opacity: currentSarOpacity }).addTo(map);
            overlayA = L.imageOverlay(urlA, q.bounds, { opacity: currentSarOpacity }).addTo(map);

            const labelA = pipeA.name.includes('.') ? pipeA.name.split('.').slice(1).join('.').trim() : pipeA.name;
            const seasonLabels = { "spring": "Весна", "summer": "Лето", "autumn": "Осень", "winter": "Зима" };
            const sTag = ` [${seasonLabels[currentSeason] || currentSeason}]`;
            document.getElementById('badge-left').innerText = "A: " + labelA + sTag;
            document.getElementById('badge-right').innerText = "B: " + labelB + sTag;

            applyClip();
            updateMetricsTable();
        }

        function applyClip() {
            const divider = document.getElementById('swipe-divider');
            divider.style.left = splitPct + '%';

            if (!overlayA) return;
            const elA = overlayA.getElement();
            if (elA) {
                const mapWidth = map.getSize().x;
                const splitPx = (mapWidth * splitPct) / 100.0;
                const imgRect = elA.getBoundingClientRect();
                const mapRect = document.getElementById('map').getBoundingClientRect();

                const leftOffset = imgRect.left - mapRect.left;
                const clipX = splitPx - leftOffset;

                if (clipX <= 0) {
                    elA.style.clipPath = 'polygon(0 0, 0 0, 0 100%, 0 100%)';
                } else if (clipX >= imgRect.width) {
                    elA.style.clipPath = 'none';
                } else {
                    elA.style.clipPath = `polygon(0 0, ${clipX}px 0, ${clipX}px 100%, 0 100%)`;
                }
            }
        }

        function computeMetricDelta(metricKey, vA, vB, refPsi1 = null) {
            if (metricKey === 'judge1_status') {
                if (!vA || !vB) {
                    return { deltaStr: '-', bgStyle: 'background: rgba(255,255,255,0.05); color: #888;', isBetter: null };
                }
                const tier = (st) => st === 'PASS' ? 3 : (st === 'MIXED' ? 2 : ((st === 'RATIO_EXPLODE' || st === 'NAN_OUTPUT') ? 0 : 1));
                const score = tier(vB) - tier(vA);
                const arrow = score > 0 ? '▲' : (score < 0 ? '▼' : '●');
                const deltaStr = (vA === vB) ? `● ${vB}` : `${arrow} ${vA} → ${vB}`;
                const bgStyle = score > 0
                    ? 'background: rgba(0, 230, 118, 0.30); color: #00e676; border: 1px solid rgba(0, 230, 118, 0.55);'
                    : (score < 0
                        ? 'background: rgba(255, 23, 68, 0.30); color: #ff5252; border: 1px solid rgba(255, 23, 68, 0.55);'
                        : 'background: rgba(255, 255, 255, 0.06); color: #cfd8dc; border: 1px solid rgba(255, 255, 255, 0.12);');
                return { deltaStr, bgStyle, isBetter: score > 0, score };
            }
            if (typeof vA !== 'number' || typeof vB !== 'number' || !Number.isFinite(vA) || !Number.isFinite(vB)) {
                return { deltaStr: '-', bgStyle: 'background: rgba(255,255,255,0.05); color: #888;', isBetter: null };
            }
            if (metricKey === 'looks_est' || metricKey === 'judge1_psi1_target' || metricKey === 'judge1_rho_s_target') {
                return { deltaStr: 'константа', bgStyle: 'background: rgba(255,255,255,0.05); color: #90a4ae;', isBetter: null };
            }
            const diff = vB - vA;
            let score = 0; // > 0: improved, < 0: worsened

            if (metricKey === 'enl') {
                score = diff / Math.max(Math.abs(vA), 1.0);
            } else if (metricKey === 'epi') {
                // EPI: выше = лучше сохранение границ (при условии прохождения Судьи 1)
                score = diff / Math.max(Math.abs(vA), 0.05);
            } else if (metricKey === 'bias_db' || metricKey === 'moran_i') {
                const distA = Math.abs(vA);
                const distB = Math.abs(vB);
                score = (distA - distB) / Math.max(distA, 0.05);
            } else if (metricKey === 'ratio_var') {
                const targetVar = (typeof refPsi1 === 'number' && Number.isFinite(refPsi1) && refPsi1 > 0.01) ? refPsi1 : 0.227;
                const distA = Math.abs(vA - targetVar);
                const distB = Math.abs(vB - targetVar);
                score = (distA - distB) / Math.max(distA, 0.05);
            } else if (metricKey === 'judge1_score' || metricKey === 'vh_judge1_score') {
                score = diff / 0.10;
            } else if (metricKey === 'ssi' || metricKey === 'smpi' || metricKey === 'time_ms') {
                score = -diff / Math.max(Math.abs(vA), 0.05);
            } else if (metricKey === 'psnr' || metricKey === 'ssim') {
                score = diff / Math.max(Math.abs(vA), 0.05);
            } else if (metricKey === 'judge1_bias_db' || metricKey === 'judge1_d_rho' || metricKey === 'vh_bias_db') {
                const distA = Math.abs(vA);
                const distB = Math.abs(vB);
                score = (distA - distB) / Math.max(distA, 0.05);
            } else if (metricKey === 'judge2_mse_ln' || metricKey === 'judge2_rmse_pct' || metricKey === 'vh_judge2_mse_ln' || metricKey === 'vh_judge2_rmse_pct') {
                score = -diff / Math.max(Math.abs(vA), 0.01);
            } else if (metricKey === 'judge1_var_ln_r') {
                const targetPsi1 = (typeof refPsi1 === 'number' && Number.isFinite(refPsi1) && refPsi1 > 0.01) ? refPsi1 : 0.22;
                const distA = Math.abs(vA - targetPsi1);
                const distB = Math.abs(vB - targetPsi1);
                score = (distA - distB) / Math.max(distA, 0.05);
            }

            const t = Math.max(-1.0, Math.min(1.0, score));
            const sign = diff > 0 ? '+' : '';
            const arrow = score > 0.001 ? '▲' : (score < -0.001 ? '▼' : '●');
            
            let deltaText = '';
            if (metricKey === 'time_ms') {
                deltaText = `${arrow} ${sign}${diff.toFixed(2)} мс`;
            } else if (metricKey === 'enl' || metricKey === 'psnr' || metricKey === 'judge2_rmse_pct' || metricKey === 'vh_judge2_rmse_pct') {
                deltaText = `${arrow} ${sign}${diff.toFixed(2)}`;
            } else {
                deltaText = `${arrow} ${sign}${diff.toFixed(3)}`;
            }

            let bgStyle = '';
            if (t > 0.01) {
                const alpha = 0.15 + 0.45 * t;
                const borderAlpha = 0.30 + 0.50 * t;
                bgStyle = `background: rgba(0, 230, 118, ${alpha.toFixed(2)}); color: #00e676; border: 1px solid rgba(0, 230, 118, ${borderAlpha.toFixed(2)});`;
            } else if (t < -0.01) {
                const absT = Math.abs(t);
                const alpha = 0.15 + 0.45 * absT;
                const borderAlpha = 0.30 + 0.50 * absT;
                bgStyle = `background: rgba(255, 23, 68, ${alpha.toFixed(2)}); color: #ff5252; border: 1px solid rgba(255, 23, 68, ${borderAlpha.toFixed(2)});`;
            } else {
                bgStyle = `background: rgba(255, 255, 255, 0.06); color: #cfd8dc; border: 1px solid rgba(255, 255, 255, 0.12);`;
            }

            return { deltaStr: deltaText, bgStyle, isBetter: score > 0.01, score };
        }

        function updateMetricsTable() {
            const q = DATA[currentQuad];
            const currentPipelines = (q.seasons && q.seasons[currentSeason]) ? q.seasons[currentSeason] : q.pipelines;
            // Исключаем служебные ключи (маска точечных отражателей) из таблицы метрик
            let pipeKeys = Object.keys(currentPipelines).filter(k => !k.startsWith('_'));

            const pipeA = currentPipelines[currentPipeA] || currentPipelines[pipeKeys[0]];
            const pipeB = currentPipelines[currentPipeB] || currentPipelines[pipeKeys[0]];
            const nameA = pipeA.name;
            const nameB = (isCustomBActive && bMode === 'custom') ? ("Каскад: " + customStages.map(s => s.op).join(' → ')) : pipeB.name;
            const metricsA = pipeA.metrics || {};
            const metricsB = (isCustomBActive && customBMetrics) ? customBMetrics : (pipeB.metrics || {});
            const scenePsi1Target = (typeof metricsA.judge1_psi1_target === 'number')
                ? metricsA.judge1_psi1_target
                : (typeof metricsB.judge1_psi1_target === 'number' ? metricsB.judge1_psi1_target : null);

            const allMetricDefs = [
                // Приоритет диагностики: вердикт Судьи 1, RMSE, MSE_ln, затем остальные поля.
                { key: 'judge1_status', name: 'Судья 1: Статус', group: 'judges', format: v => v ? `<span style="padding:2px 6px; border-radius:3px; font-weight:bold; ${v==='PASS'?'background:#00e676;color:#000':(v==='MIXED'?'background:#90caf9;color:#000':'background:#ff5252;color:#fff')}">${escapeHtml(v)}</span>` : '-' },
                { key: 'judge1_score', name: 'Судья 1: Скор [0..1]', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'judge2_rmse_pct', name: 'Судья 2: RMSE (%)', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(2) + '%' : (v || '-') },
                { key: 'judge2_mse_ln', name: 'Судья 2: Риск MSE ln', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'judge1_bias_db', name: 'Судья 1: Bias r (дБ)', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'judge1_var_ln_r', name: 'Судья 1: Var(ln r)', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'judge1_psi1_target', name: 'Судья 1: Цель ψ₁(L)', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'judge1_rho_s_target', name: 'Судья 1: Цель ρ_s', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'judge1_d_rho', name: 'Судья 1: Δρ(1) (автокорр.)', group: 'judges', format: v => typeof v === 'number' ? (v > 0 ? '+' : '') + v.toFixed(4) : (v || '-') },
                { key: 'looks_est', name: 'Оценка L (взгляды)', group: 'judges', format: v => typeof v === 'number' ? v.toFixed(2) : (v || '-') },
                // Классические и эталонные метрики идут после полей судей.
                { key: 'enl', name: 'ENL (Гладкость)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(2) : (v || '-') },
                { key: 'epi', name: 'EPI (Границы)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'bias_db', name: 'Bias (дБ)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'ratio_var', name: 'Var(r) (→ 1/L)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'moran_i', name: "Moran's I (→ 0.0)", group: 'classic', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'ssi', name: 'SSI (< 1.0)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'smpi', name: 'SMPI (Качество)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'vh_judge1_score', name: 'VH: Скор Судьи 1', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(4) : (v || '-') },
                { key: 'vh_judge2_rmse_pct', name: 'VH: Судья 2 RMSE (%)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(2) + '%' : (v || '-') },
                { key: 'vh_bias_db', name: 'VH: Bias (дБ)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'psnr', name: 'PSNR vs GT (дБ)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(2) : (v || '-') },
                { key: 'ssim', name: 'SSIM vs GT', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(3) : (v || '-') },
                { key: 'time_ms', name: 'Время работы (мс)', group: 'classic', format: v => typeof v === 'number' ? v.toFixed(2) + ' мс' : (v || '-') },
            ];

            const metricDefs = allMetricDefs.filter(m => {
                if (currentMetricGroup === 'judges') return m.group === 'judges';
                if (currentMetricGroup === 'classic') return m.group === 'classic';
                return true;
            });

            const cardEl = document.getElementById('gis-pair-comparison');
            if (cardEl) {
                const shortA = nameA.includes('.') ? nameA.split('.').slice(1).join('.').trim() : nameA;
                const shortB = nameB.includes('.') ? nameB.split('.').slice(1).join('.').trim() : nameB;

                let rowsHtml = metricDefs.map(m => {
                    const vA = metricsA[m.key];
                    const vB = (m.key === 'time_ms' && isCustomBActive && customBMetrics) 
                        ? (customBMetrics.compute_time_ms || customBMetrics.time_ms || customBMetrics.timeMs) 
                        : metricsB[m.key];
                    const d = computeMetricDelta(m.key, vA, vB, scenePsi1Target);
                    const fmtA = m.format(vA);
                    const fmtB = m.format(vB);

                    return `
                        <tr style="border-bottom: 1px solid rgba(255,255,255,0.05);">
                            <td style="padding: 4px 6px; font-weight: 600; color: #cfd8dc;">${m.name}</td>
                            <td style="padding: 4px 6px; text-align: right; color: #8c9eff; font-family: monospace;">${fmtA}</td>
                            <td style="padding: 4px 6px; text-align: right; color: #69f0ae; font-family: monospace; font-weight: bold;">${fmtB}</td>
                            <td style="padding: 4px 6px; text-align: center;">
                                <span style="display: inline-block; padding: 2px 7px; border-radius: 4px; font-weight: bold; font-size: 0.72rem; font-family: monospace; ${d.bgStyle}">
                                    ${d.deltaStr}
                                </span>
                            </td>
                        </tr>
                    `;
                }).join('');

                cardEl.innerHTML = `
                    <div style="background: #191a24; border: 1px solid #2f2f3d; border-radius: 8px; padding: 10px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; padding-bottom: 6px; border-bottom: 1px solid #2c2d3d;">
                            <span style="background: rgba(61, 90, 254, 0.25); color: #8c9eff; border: 1px solid #3d5afe; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.74rem;">[A] ${shortA}</span>
                            <span style="color: #9fa8da; font-size: 0.70rem; font-weight: 600;">Сравнение A ➔ B</span>
                            <span style="background: rgba(0, 230, 118, 0.25); color: #69f0ae; border: 1px solid #00e676; padding: 2px 8px; border-radius: 4px; font-weight: bold; font-size: 0.74rem;">[B] ${shortB}</span>
                        </div>
                        <table style="width: 100%; border-collapse: collapse; font-size: 0.74rem;">
                            <thead>
                                <tr style="color: #8c9eff; border-bottom: 1px solid #333346; text-align: left;">
                                    <th style="padding: 4px 6px;">Метрика</th>
                                    <th style="padding: 4px 6px; text-align: right;">Слой A</th>
                                    <th style="padding: 4px 6px; text-align: right; color: #69f0ae;">Слой B</th>
                                    <th style="padding: 4px 6px; text-align: center; color: #e0e0e8;">Δ (B - A)</th>
                                </tr>
                            </thead>
                            <tbody>
                                ${rowsHtml}
                            </tbody>
                        </table>
                    </div>
                `;
            }

            const thead = document.querySelector('.metrics-table thead');
            const tbody = document.getElementById('metrics-body');

            let headers = pipeKeys.map(k => {
                const n = currentPipelines[k].name;
                const shortName = n.includes('.') ? n.split('.').slice(1).join('.').trim().split(' ')[0] : n;
                const isA = (k === currentPipeA);
                const isB = (k === currentPipeB && !isCustomBActive);
                if (isA) {
                    return `<th style="color: #8c9eff; border-bottom: 2px solid #3d5afe; background: rgba(61,90,254,0.15);">[A] ${shortName}</th>`;
                } else if (isB) {
                    return `<th style="color: #69f0ae; border-bottom: 2px solid #00e676; background: rgba(0,230,118,0.15);">[B] ${shortName}</th>`;
                }
                return `<th>${shortName}</th>`;
            }).join('');

            if (isCustomBActive && customBMetrics) {
                headers += `<th style="color:#00e676; border-left: 2px solid #00e676; border-bottom: 2px solid #00e676; background: rgba(0,230,118,0.2);">[B] Каскад</th>`;
            }

            thead.innerHTML = `<tr><th>Метрика</th>${headers}</tr>`;

            tbody.innerHTML = metricDefs.map(m => {
                const vA = metricsA[m.key];

                let cells = pipeKeys.map(k => {
                    const metrics = currentPipelines[k].metrics || {};
                    const val = metrics[m.key];
                    const formatted = m.format(val);
                    const isA = (k === currentPipeA);
                    const isB = (k === currentPipeB && !isCustomBActive);

                    if (isA) {
                        return `<td style="color: #8c9eff; font-weight: bold; background: rgba(61,90,254,0.12); border-left: 1px solid #3d5afe; border-right: 1px solid #3d5afe;">${formatted}</td>`;
                    } else if (isB) {
                        const d = computeMetricDelta(m.key, vA, val);
                        return `<td style="font-weight: bold; border-left: 1px solid #00e676; border-right: 1px solid #00e676; ${d.bgStyle}">${formatted}</td>`;
                    }
                    return `<td>${formatted}</td>`;
                }).join('');

                if (isCustomBActive && customBMetrics) {
                    const valCustom = (m.key === 'time_ms') 
                        ? (customBMetrics.compute_time_ms || customBMetrics.time_ms || customBMetrics.timeMs) 
                        : customBMetrics[m.key];
                    const d = computeMetricDelta(m.key, vA, valCustom);
                    cells += `<td style="font-weight:bold; border-left: 2px solid #00e676; ${d.bgStyle}">${m.format(valCustom)}</td>`;
                }

                return `<tr><td><b>${m.name}</b></td>${cells}</tr>`;
            }).join('');
        }

        function onQuadChange() {
            const q = DATA[currentQuad];
            
            // Подсветка активного полигона на карте
            for (const k in scenePolygons) {
                if (scenePolygons[k]) {
                    const isCur = (k === currentQuad);
                    scenePolygons[k].setStyle({
                        color: isCur ? '#00e676' : '#3d5afe',
                        weight: isCur ? 2 : 1,
                        fill: false,
                        fillOpacity: 0.0,
                        dashArray: isCur ? null : '4, 4'
                    });
                }
            }

            const qDescEl = document.getElementById('quadrant-desc');
            if (qDescEl) {
                qDescEl.innerHTML = (typeof marked !== 'undefined' && marked.parse) ? marked.parse(q.desc) : q.desc;
                if (typeof renderMathInElement === 'function') {
                    renderMathInElement(qDescEl, {
                        delimiters: [
                            {left: '$$', right: '$$', display: true},
                            {left: '$', right: '$', display: false}
                        ],
                        throwOnError: false
                    });
                }
            }

            map.flyTo(q.center, q.zoom, { duration: 1.0 });
            populateSeasonSelect();
            populatePipeSelects();
            isCustomBActive = false;
            customBImageUrl = null;
            customBMetrics = null;
            seasonalAImageUrl = null;
            seasonalAMetrics = null;
            const statusBox = document.getElementById('custom-status-box');
            if (statusBox) statusBox.style.display = 'none';
            if (bMode === 'custom') {
                runCustomPipeline();
            } else {
                updateLayers();
            }
            updateMetricsTable();
        }

        document.getElementById('quadrant-select').addEventListener('change', (e) => {
            currentQuad = e.target.value;
            onQuadChange();
        });

        document.getElementById('pipe-a-select').addEventListener('change', (e) => {
            currentPipeA = e.target.value;
            seasonalAImageUrl = null;
            updateLayers();
        });

        document.getElementById('pipe-b-select').addEventListener('change', (e) => {
            currentPipeB = e.target.value;
            isCustomBActive = false;
            updateLayers();
        });

        document.querySelectorAll('#layer-group .radio-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                document.querySelectorAll('#layer-group .radio-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                currentLayer = btn.getAttribute('data-layer');
                if (bMode === 'custom' && isCustomBActive) {
                    runCustomPipeline();
                } else {
                    updateLayers();
                }
            });
        });

        document.getElementById('opacity-slider').addEventListener('input', (e) => {
            setSarOpacity(e.target.value);
        });

        let isDragging = false;
        const divider = document.getElementById('swipe-divider');
        const container = document.getElementById('map-container');

        divider.addEventListener('mousedown', () => { isDragging = true; });
        window.addEventListener('mouseup', () => { isDragging = false; });
        window.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            const rect = container.getBoundingClientRect();
            let x = e.clientX - rect.left;
            x = Math.max(10, Math.min(rect.width - 10, x));
            splitPct = (x / rect.width) * 100.0;
            applyClip();
        });

        map.on('move', applyClip);
        map.on('zoom', applyClip);
        map.on('resize', applyClip);

        // =========================================================================
        // BENCHMARK MODE LOGIC
        // =========================================================================
        let currentBenchId = "vitale";
        let currentBenchPipeA = "noisy";
        let currentBenchPipeB = "resnet";
        let benchSplitPct = 50.0;
        let isBenchDragging = false;

        function updateBenchMetricsTable(b) {
            const table = document.getElementById('bench-metrics-table');
            if (!table) return;
            const thead = table.querySelector('thead');
            const tbody = document.getElementById('bench-metrics-body');
            thead.innerHTML = `
                <tr>
                    <th style="text-align: left; padding: 4px 6px;">Метод</th>
                    <th style="padding: 4px 4px;">ENL</th>
                    <th style="padding: 4px 4px;">EPI</th>
                    <th style="padding: 4px 4px;">Bias</th>
                    <th style="padding: 4px 4px;">PSNR</th>
                    <th style="padding: 4px 4px;">SSIM</th>
                </tr>
            `;
            const pairKeys = Object.keys(b.pairs);
            let rowsHtml = pairKeys.map(k => {
                const p = b.pairs[k];
                const m = p.metrics || {};
                const isA = (k === currentBenchPipeA);
                const isB = (k === currentBenchPipeB && !isBenchCustomBActive);
                let rowBg = "";
                if (isA && isB) rowBg = "background: rgba(140, 158, 255, 0.25);";
                else if (isA) rowBg = "background: rgba(61, 90, 254, 0.2);";
                else if (isB) rowBg = "background: rgba(0, 230, 118, 0.2);";
                
                const enlStr = typeof m.enl === 'number' ? m.enl.toFixed(2) : (m.enl !== undefined ? m.enl : '-');
                const epiStr = typeof m.epi === 'number' ? m.epi.toFixed(3) : (m.epi !== undefined ? m.epi : '-');
                const biasStr = typeof m.bias_db === 'number' ? m.bias_db.toFixed(2) : (m.bias_db !== undefined ? m.bias_db : '-');
                const psnrStr = typeof m.psnr === 'number' ? m.psnr.toFixed(1) : (m.psnr !== undefined ? m.psnr : '-');
                const ssimStr = typeof m.ssim === 'number' ? m.ssim.toFixed(3) : (m.ssim !== undefined ? m.ssim : '-');
                
                const shortName = p.name.includes('.') ? p.name.split('.').slice(1).join('.').trim() : p.name;
                const prefix = isA ? '<span style="color:#3d5afe;font-weight:bold;">[A] </span>' : (isB ? '<span style="color:#00e676;font-weight:bold;">[B] </span>' : '');

                return `<tr style="${rowBg}">
                    <td style="text-align: left; padding: 3px 6px;">${prefix}${shortName}</td>
                    <td style="padding: 3px 4px;">${enlStr}</td>
                    <td style="padding: 3px 4px;">${epiStr}</td>
                    <td style="padding: 3px 4px;">${biasStr}</td>
                    <td style="padding: 3px 4px;">${psnrStr}</td>
                    <td style="padding: 3px 4px;">${ssimStr}</td>
                </tr>`;
            }).join('');

            if (isBenchCustomBActive && benchCustomBMetrics) {
                const cm = benchCustomBMetrics;
                const enlStr = typeof cm.enl === 'number' ? cm.enl.toFixed(2) : '-';
                const epiStr = typeof cm.epi === 'number' ? cm.epi.toFixed(3) : '-';
                const biasStr = typeof cm.bias_db === 'number' ? cm.bias_db.toFixed(2) : '-';
                const psnrStr = typeof cm.psnr === 'number' ? cm.psnr.toFixed(1) : '-';
                const ssimStr = typeof cm.ssim === 'number' ? cm.ssim.toFixed(3) : '-';
                rowsHtml += `<tr style="background: rgba(0, 230, 118, 0.25); border-left: 2px solid #00e676;">
                    <td style="text-align: left; padding: 3px 6px; font-weight: bold; color: #00e676;">[B] Каскад: ${benchCustomStages.join(' → ')}</td>
                    <td style="padding: 3px 4px; font-weight: bold;">${enlStr}</td>
                    <td style="padding: 3px 4px; font-weight: bold;">${epiStr}</td>
                    <td style="padding: 3px 4px; font-weight: bold;">${biasStr}</td>
                    <td style="padding: 3px 4px; font-weight: bold;">${psnrStr}</td>
                    <td style="padding: 3px 4px; font-weight: bold;">${ssimStr}</td>
                </tr>`;
            }

            tbody.innerHTML = rowsHtml;
        }

        function getActiveBench() {
            if (!DATA._benchmarks || DATA._benchmarks.length === 0) return null;
            return DATA._benchmarks.find(item => item.id === currentBenchId) || DATA._benchmarks[0];
        }

        function updateBenchView() {
            const b = getActiveBench();
            if (!b) {
                const t = document.getElementById('bench-title-text');
                if (t) t.innerText = 'Эталоны научных статей недоступны';
                const d = document.getElementById('bench-paper-desc');
                if (d) d.innerHTML = 'Каталог <code>данные/paper_results</code> с эталонными изображениями статей отсутствует — раздел бенчмарков не заполнен. Остальные разделы анализатора работают в полном объёме.';
                const sel = document.getElementById('bench-select');
                if (sel) sel.innerHTML = '';
                const sA = document.getElementById('bench-pipe-a');
                const sB = document.getElementById('bench-pipe-b');
                if (sA) sA.innerHTML = '';
                if (sB) sB.innerHTML = '';
                return;
            }
            document.getElementById('bench-title-text').innerText = b.title;
            document.getElementById('bench-paper-tag').innerText = b.paper_name || b.paper || '';
            const bDescEl = document.getElementById('bench-paper-desc');
            if (bDescEl) {
                bDescEl.innerHTML = (typeof marked !== 'undefined' && marked.parse) ? marked.parse(b.desc) : b.desc;
                if (typeof renderMathInElement === 'function') {
                    renderMathInElement(bDescEl, {
                        delimiters: [
                            {left: '$$', right: '$$', display: true},
                            {left: '$', right: '$', display: false}
                        ],
                        throwOnError: false
                    });
                }
            }
            document.getElementById('bench-strip-img').src = b.strip_img;

            const pairKeys = Object.keys(b.pairs);
            const selectA = document.getElementById('bench-pipe-a');
            const selectB = document.getElementById('bench-pipe-b');
            selectA.innerHTML = pairKeys.map(k => `<option value="${k}">${b.pairs[k].name}</option>`).join('');
            selectB.innerHTML = pairKeys.map(k => `<option value="${k}">${b.pairs[k].name}</option>`).join('');

            if (!pairKeys.includes(currentBenchPipeA)) currentBenchPipeA = pairKeys[0];
            if (!pairKeys.includes(currentBenchPipeB)) currentBenchPipeB = pairKeys.length > 1 ? pairKeys[1] : pairKeys[0];

            selectA.value = currentBenchPipeA;
            selectB.value = currentBenchPipeB;

            isBenchCustomBActive = false;
            renderBenchImages();
        }

        function renderBenchImages() {
            const b = getActiveBench();
            if (!b || !b.pairs) return;
            const pairA = b.pairs[currentBenchPipeA];

            let imgBUrl = "";
            let nameB = "";
            let mB = {};

            if (isBenchCustomBActive && benchCustomBImageUrl) {
                imgBUrl = benchCustomBImageUrl;
                nameB = "Каскад: " + benchCustomStages.map(s => (typeof s === 'string' ? s : s.op)).join(' → ');
                mB = benchCustomBMetrics || {};
            } else {
                const pairB = b.pairs[currentBenchPipeB];
                imgBUrl = pairB.img;
                nameB = pairB.name;
                mB = pairB.metrics || {};
            }

            document.getElementById('bench-img-a').src = pairA.img;
            document.getElementById('bench-img-b').src = imgBUrl;
            document.getElementById('bench-badge-a').innerText = "A: " + pairA.name;
            document.getElementById('bench-badge-b').innerText = "B: " + nameB;

            const mBox = document.getElementById('bench-pair-metrics');
            if (mBox) {
                const mA = pairA.metrics || {};
                const fmt = (v, digits) => typeof v === 'number' ? v.toFixed(digits) : (v !== undefined ? v : '-');
                mBox.innerHTML = `
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 0.74rem;">
                        <div style="background: rgba(61, 90, 254, 0.15); border: 1px solid #3d5afe; border-radius: 4px; padding: 6px;">
                            <div style="color: #8c9eff; font-weight: bold; margin-bottom: 4px;">Слой A: ${escapeHtml(pairA.name.split('.')[1] || pairA.name)}</div>
                            <div><b>ENL:</b> ${fmt(mA.enl, 2)}</div>
                            <div><b>EPI:</b> ${fmt(mA.epi, 3)}</div>
                            <div><b>Bias:</b> ${fmt(mA.bias_db, 2)} дБ</div>
                            <div><b>PSNR:</b> ${fmt(mA.psnr, 1)} дБ</div>
                            <div><b>SSIM:</b> ${fmt(mA.ssim, 3)}</div>
                        </div>
                        <div style="background: rgba(0, 230, 118, 0.15); border: 1px solid #00e676; border-radius: 4px; padding: 6px;">
                            <div style="color: #69f0ae; font-weight: bold; margin-bottom: 4px;">Слой B: ${escapeHtml(nameB.split('.')[1] || nameB)}</div>
                            <div><b>ENL:</b> ${fmt(mB.enl, 2)}</div>
                            <div><b>EPI:</b> ${fmt(mB.epi, 3)}</div>
                            <div><b>Bias:</b> ${fmt(mB.bias_db, 2)} дБ</div>
                            <div><b>PSNR:</b> ${fmt(mB.psnr, 1)} дБ</div>
                            <div><b>SSIM:</b> ${fmt(mB.ssim, 3)}</div>
                        </div>
                    </div>
                `;
            }

            updateBenchMetricsTable(b);
            applyBenchClip();
        }

        function applyBenchClip() {
            const d = document.getElementById('bench-divider');
            const imgA = document.getElementById('bench-img-a');
            d.style.left = benchSplitPct + '%';
            imgA.style.clipPath = `polygon(0 0, ${benchSplitPct}% 0, ${benchSplitPct}% 100%, 0 100%)`;
        }

        document.getElementById('bench-select').addEventListener('change', (e) => {
            currentBenchId = e.target.value;
            const b = getActiveBench();
            if (!b) return;
            const pairKeys = Object.keys(b.pairs);
            currentBenchPipeA = pairKeys[0];
            currentBenchPipeB = pairKeys.length > 1 ? pairKeys[1] : pairKeys[0];
            updateBenchView();
        });

        document.getElementById('bench-pipe-a').addEventListener('change', (e) => {
            currentBenchPipeA = e.target.value;
            renderBenchImages();
        });

        document.getElementById('bench-pipe-b').addEventListener('change', (e) => {
            currentBenchPipeB = e.target.value;
            isBenchCustomBActive = false;
            renderBenchImages();
        });

        const bDivider = document.getElementById('bench-divider');
        const bWrap = document.getElementById('bench-canvas-wrap');
        bDivider.addEventListener('mousedown', () => { isBenchDragging = true; });
        window.addEventListener('mouseup', () => { isBenchDragging = false; });
        window.addEventListener('mousemove', (e) => {
            if (!isBenchDragging) return;
            const rect = bWrap.getBoundingClientRect();
            let x = e.clientX - rect.left;
            x = Math.max(0, Math.min(rect.width, x));
            benchSplitPct = (x / rect.width) * 100.0;
            applyBenchClip();
        });

        function populateBenchSelect() {
            const bSelect = document.getElementById('bench-select');
            if (!bSelect || !DATA._benchmarks || DATA._benchmarks.length === 0) return;
            bSelect.innerHTML = DATA._benchmarks.map(b => 
                `<option value="${b.id}">📄 ${b.paper_name || b.title || b.id}</option>`
            ).join('');
            if (!DATA._benchmarks.some(b => b.id === currentBenchId)) {
                currentBenchId = DATA._benchmarks[0].id;
            }
            bSelect.value = currentBenchId;
        }

        populateBenchSelect();
        populatePipeSelects();
        onQuadChange();
        renderCustomStages();
        renderBenchCustomStages();

        function escapeHtml(s) {
            return String(s == null ? '' : s)
                .replace(/&/g, '&amp;')
                .replace(/</g, '&lt;')
                .replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;')
                .replace(/'/g, '&#39;');
        }

        function fmtNum(v, digits = 2, suffix = '') {
            return (typeof v === 'number' && Number.isFinite(v)) ? (v.toFixed(digits) + suffix) : '—';
        }

        function statusBadgeHtml(st) {
            const s = String(st || '—');
            const bg = s === 'PASS' ? '#00e676' : (s === 'MIXED' ? '#90caf9' : (s === 'IDENTITY_DEGEN' ? '#ffa726' : (s === 'BIAS_FAIL' ? '#ef5350' : '#455a64')));
            const fg = (s === 'PASS' || s === 'MIXED' || s === 'IDENTITY_DEGEN') ? '#000' : '#fff';
            return `<span style="display:inline-block; padding:1px 5px; border-radius:3px; font-weight:700; font-size:0.68rem; background:${bg}; color:${fg};">${escapeHtml(s)}</span>`;
        }

        function renderAblationTable() {
            const tbody = document.getElementById('ablation-all-body');
            const statsEl = document.getElementById('ablation-summary-stats');
            const badgeEl = document.getElementById('ablation-header-badge');
            if (!tbody) return;

            const payload = window.ABLATION_BEST || {};
            const allRows = Array.isArray(payload.methods) ? payload.methods.slice() : [];
            const passCountTotal = allRows.filter(r => r.best_status === 'PASS').length;
            const mixedCountTotal = allRows.filter(r => r.best_status === 'MIXED').length;
            const improvedCount = allRows.filter(r => typeof r.delta_rmse_pct === 'number' && r.delta_rmse_pct < -0.05).length;

            if (statsEl) {
                statsEl.innerHTML = allRows.length > 0
                    ? `Всего методов в сводке: <b>${allRows.length}</b><br>`
                      + `С итоговым статусом <b>PASS</b>: <b>${passCountTotal}</b> · <b>MIXED</b>: <b>${mixedCountTotal}</b><br>`
                      + `Улучшили RMSE относительно default: <b>${improvedCount}</b>`
                    : `Данные <code>all_42_methods_best.json</code> ещё не загружены в HTML.`;
            }
            if (badgeEl) {
                badgeEl.innerText = allRows.length > 0 ? `Методов: ${allRows.length} | PASS: ${passCountTotal} | MIXED: ${mixedCountTotal}` : 'Нет данных абляции';
            }

            if (allRows.length === 0) {
                tbody.innerHTML = `<tr><td colspan="13" style="text-align:center; padding:18px; color:#9fa8da;">Нет данных абляции. Запустите консолидацию и пересоберите HTML.</td></tr>`;
                return;
            }

            const search = (document.getElementById('ablation-search')?.value || '').trim().toLowerCase();
            const catFilter = document.getElementById('ablation-cat-filter')?.value || 'all';
            const sortBy = document.getElementById('ablation-sort')?.value || 'score_desc';

            let rows = allRows.filter(r => {
                if (catFilter !== 'all' && r.category !== catFilter) return false;
                if (search) {
                    const hay = `${r.filter_id || ''} ${r.filter_name || ''} ${r.best_kwargs_json || ''} ${r.improvement_note || ''}`.toLowerCase();
                    if (!hay.includes(search)) return false;
                }
                return true;
            });

            rows.sort((a, b) => {
                const n = (v, fb) => (typeof v === 'number' && Number.isFinite(v)) ? v : fb;
                if (sortBy === 'rmse_asc') return n(a.best_rmse_pct, 1e9) - n(b.best_rmse_pct, 1e9);
                if (sortBy === 'score_desc') return n(b.best_judge1_score, -1) - n(a.best_judge1_score, -1) || (n(a.best_rmse_pct, 1e9) - n(b.best_rmse_pct, 1e9));
                if (sortBy === 'pass_desc') return (b.best_pass_count || 0) - (a.best_pass_count || 0) || (n(a.best_rmse_pct, 1e9) - n(b.best_rmse_pct, 1e9));
                if (sortBy === 'delta_rmse_asc') return n(a.delta_rmse_pct, 1e9) - n(b.delta_rmse_pct, 1e9);
                if (sortBy === 'enl_desc') return n(b.best_enl, -1) - n(a.best_enl, -1);
                if (sortBy === 'epi_desc') return n(b.best_epi, -1) - n(a.best_epi, -1);
                return String(a.filter_name || a.filter_id).localeCompare(String(b.filter_name || b.filter_id));
            });

            tbody.innerHTML = rows.map(r => {
                const dRmse = (typeof r.delta_rmse_pct === 'number' && Number.isFinite(r.delta_rmse_pct))
                    ? `<span style="color:${r.delta_rmse_pct < -0.05 ? '#69f0ae' : (r.delta_rmse_pct > 0.05 ? '#ff8a80' : '#b0bec5')}; font-weight:700;">${r.delta_rmse_pct > 0 ? '+' : ''}${r.delta_rmse_pct.toFixed(2)}%</span>`
                    : '—';
                const canRun = r.filter_id !== 'raw';
                const btnHtml = canRun
                    ? `<button class="preset-pill" style="background:#00e676; color:#000; font-weight:700; border-color:#00c853;" onclick="applyAblationBestToMap('${escapeHtml(r.filter_id)}')">▶ На карту B</button>`
                    : `<span style="color:#78909c; font-size:0.70rem;">эталон A</span>`;
                const scoreHtml = (r.default_judge1_score != null || r.best_judge1_score != null)
                    ? `<div style="font-size:0.66rem; color:#80cbc4; margin-top:1px;">Скор: ${fmtNum(r.default_judge1_score, 3)} → <b>${fmtNum(r.best_judge1_score, 3)}</b></div>`
                    : '';
                return `
                    <tr>
                        <td style="text-align:left;">
                            <div style="font-weight:700; color:#fff;">${escapeHtml(r.filter_name || r.filter_id)}</div>
                            <div style="font-size:0.68rem; color:#8c9eff; font-family:monospace;">${escapeHtml(r.filter_id)} · ${escapeHtml(r.source_ablation || '')}</div>
                        </td>
                        <td style="text-align:left; color:#b0bec5;">${escapeHtml(r.category || '')}</td>
                        <td style="text-align:left; font-family:monospace; font-size:0.68rem; max-width:260px; white-space:normal; word-break:break-word;">
                            <div style="color:#78909c;">база: ${escapeHtml(r.default_kwargs_json || '{}')}</div>
                            <div style="color:#69f0ae; font-weight:700;">лучш: ${escapeHtml(r.best_kwargs_json || '{}')}</div>
                        </td>
                        <td style="text-align:center; white-space:nowrap;">
                            ${statusBadgeHtml(r.default_status)} → ${statusBadgeHtml(r.best_status)}
                            <div style="font-size:0.67rem; color:#9fa8da; margin-top:2px;">PASS: ${r.best_pass_count || 0}/8</div>
                            ${scoreHtml}
                        </td>
                        <td style="text-align:right; font-family:monospace; white-space:nowrap;">
                            <span style="color:#90a4ae;">${fmtNum(r.default_rmse_pct, 2, '%')}</span> → <b style="color:#fff;">${fmtNum(r.best_rmse_pct, 2, '%')}</b>
                        </td>
                        <td style="text-align:right; font-family:monospace;">${dRmse}</td>
                        <td style="text-align:right; font-family:monospace;">${fmtNum(r.best_mse_ln, 4)}</td>
                        <td style="text-align:right; font-family:monospace; white-space:nowrap;">
                            <span style="color:#90a4ae;">${fmtNum(r.default_enl, 2)}</span> → <b style="color:#80cbc4;">${fmtNum(r.best_enl, 2)}</b>
                        </td>
                        <td style="text-align:right; font-family:monospace;">${fmtNum(r.best_epi, 3)}</td>
                        <td style="text-align:right; font-family:monospace;">${fmtNum(r.best_d_rho, 4)}</td>
                        <td style="text-align:right; font-family:monospace;">${fmtNum(r.best_bias_db, 3)}</td>
                        <td style="text-align:left; font-size:0.70rem; color:#cfd8dc; max-width:170px; white-space:normal;">${escapeHtml(r.improvement_note || '')}</td>
                        <td style="text-align:center;">${btnHtml}</td>
                    </tr>
                `;
            }).join('');
        }

        function applyAblationBestToMap(filterId) {
            const rec = getBestAblationRecord(filterId);
            const op = canonicalOp(filterId);
            let kw = getDefaultKwargs(op);
            if (rec && rec.best_kwargs_json) {
                try {
                    kw = JSON.parse(rec.best_kwargs_json);
                } catch (e) {
                    kw = getDefaultKwargs(op);
                }
            }
            customStages = [{ op, kwargs: { ...kw }, openSettings: true }];
            switchMode('gis');
            setBMode('custom', true);
            runCustomPipeline();
        }

        renderAblationTable();

        function triggerMathRender() {
            if (typeof renderMathInElement === 'function') {
                renderMathInElement(document.body, {
                    delimiters: [
                        {left: '$$', right: '$$', display: true},
                        {left: '$', right: '$', display: false}
                    ],
                    throwOnError: false
                });
            }
        }
        triggerMathRender();
        document.addEventListener("DOMContentLoaded", triggerMathRender);
        window.addEventListener("load", triggerMathRender);
        setTimeout(triggerMathRender, 300);
    </script>
</body>
</html>
"""
