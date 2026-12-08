# Исследование kwargs фильтров

## Оглавление

1. [Цель и источники](#цель-и-источники)
2. [Quegan–Yu](#quegan-yu)
3. [MERLIN Extreme-Deep 10L](#merlin-extreme-deep-10l)
4. [Метрики и файлы](#метрики-и-файлы)
5. [Код и файлы](#код-и-файлы)
6. [Пределы интерпретации](#пределы-интерпретации)

## Цель и источники

Исследование полного экстремального диапазона параметров (`win`, `temporal_count`, `patch_size`, `overlap`) для `quegan_yu` и `mer_extremedeep` с записью детализированных и агрегированных таблиц в CSV, локальный Excel и Google Sheets.

Для Quegan–Yu основная ссылка для реализованной формулы — S. Quegan, J. J. Yu, *Filtering of multichannel SAR images*, IEEE TGRS 39(11), 2373–2379 (2001), DOI [10.1109/36.964973](https://doi.org/10.1109/36.964973). Ярлык проекта сохраняет «(1998)», но многоканальная формула опубликована в 2001 г.

MERLIN в статье E. Dalsasso, L. Denis, F. Tupin, *As if by magic: self-supervised training of deep despeckling networks with MERLIN* ([arXiv:2110.13148](https://arxiv.org/abs/2110.13148), DOI [10.1109/TGRS.2021.3128621](https://doi.org/10.1109/TGRS.2021.3128621)) — способ self-supervised обучения на двух вещественных компонентах одного SLC-изображения. Параметры `patch_size` и `overlap` в данном проекте управляют плиточным инференсом `MERLIN Extreme-Deep 10L` на intensity/RTC.

## Quegan–Yu

Реализуемая формула для целевой даты `k`:

```text
I_hat_k(x,y) = mean_k(x,y) * (1/M) * sum_m [ I_m(x,y) / mean_m(x,y) ]
```

`temporal_count=0` означает все даты, оставшиеся после отделения reference для Судьи 2 (`split_temporal_holdout`). Положительное `M` выбирает целевую дату и `M-1` ближайших дат.

В актуальном прогоне (`run_20261208_165813`):
- участвуют все 8 полигонов и **все 4 целевых сезона** (`winter`, `spring`, `summer`, `autumn`);
- 18 нечётных окон `win`: `1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 101, 201, 401, 801, 1023, 2047, 4095, 8191`;
- 5 значений `temporal_count`: `1, 2, 3, 4, 0`;
- итого `8 × 4 × 18 × 5 = 2880` прогонов; в `quegan_yu_summary.csv` присутствуют как глобальные агрегаты `season=ALL` (32 замера на точку), так и посезонные строки (по 8 полигонов).

Проверяемые тождества:
- `win=1` даёт `mean_m=I_m`, выход тождественен целевому кадру при любом `temporal_count`.
- `temporal_count=1` выбирает только целевую дату; выход инвариантен к `win`.
- При 4 сезонах и удержании 1 reference для Судьи 2 доступны 3 даты, поэтому `temporal_count=3`, `4` и `0` совпадают.
- При `win >= 4095` окно превышает удвоенный размер растров; оценка стабилизируется на уровне глобальной нормировки.

## MERLIN Extreme-Deep 10L

Протокол устранён от смешивания разных размеров кропа (`crop_px`) и от искусственных пропусков (`SKIPPED_MEMORY_LIMIT`, `SKIPPED_TILE_LIMIT`):
1. `fixed_crop_128px_patch_sweep`: фиксированный центральный участок `128×128` на всех 8 сценах (`overlap=0`, `batch_size=1024`, `max_tiles=100000`) для 22 значений `patch_size` от `1` до `1024`. Сравнивает масштабы тайлов на тождественных пикселях и одинаковой нормировке `[min, p99.5]`.
2. `full_scene_no_overlap`: полные растры всех 8 сцен при `overlap=0` (`batch_size=512`) для 14 значений `patch_size` от `16` до `1280` (при `patch_size >= 64` активен FP16 AMP и контроль бюджета пикселей на батч).
3. `full_scene_proportional_overlap`: полные растры при `overlap = floor(0.125 × patch_size)` для `patch_size` от `64` до `1280` (10 точек).
4. `overlap_sweep_200px_p128`: фиксированный участок `200×200` (помещается без обрезки во всех 8 сценах с `min(H, W) >= 650`), `patch_size=128`, 17 значений `overlap` от `0` до `127` (`stride_px` от `128` до `1`).
5. `overlap_sweep_288px_p256`: фиксированный участок `288×288`, `patch_size=256`, 21 значение `overlap` от `0` до `255` (`stride_px` от `256` до `1`).

Итого `84` конфигурации на сцену × `8` сцен = `672` строки со статусом `OK` и единой provenance (`0` пропусков).

## Метрики и файлы

Используется `compute_metrics(..., looks=4.4, ref2_lin=ref2)`:
- `judge1_status`, `judge1_bias_db`, `judge1_var_ln_r`, `judge1_psi1_target`, `judge1_d_rho`;
- `judge2_mse_ln`, `judge2_rmse_pct = 100 * sqrt(max(judge2_mse_ln, 0))`;
- `looks_est`, `enl`, `epi`, `bias_db`, `ssi`, `smpi`, `ratio_var`, `moran_i`, `elapsed_seconds`.

## Код и файлы

| Файл | Назначение |
|---|---|
| `HTML Визуализация/код/temporal_holdout.py` | Выбор следующего доступного сезона и его удержание для Судьи 2. |
| `HTML Визуализация/код/filters_proposed.py` | Реализация Quegan–Yu и валидация `win`, `temporal_count`. |
| `HTML Визуализация/код/filters_suite.py` | Плиточный инференс `_run_dl_tiled` с бюджетом пикселей на батч и AMP. |
| `HTML Визуализация/код/experiments/run_filter_ablation.py` | Несмещённый sweep параметров, агрегаты CSV, проверка полноты и `latest_run.json`. |
| `tests/test_ablation_source_validation.py` | Проверка полноты конфигураций MERLIN, запрета пропусков и единой provenance. |
| `tests/test_merlin_ablation_unpack.py` | Проверка распаковки, агрегирования и прогона всех конфигураций. |

CSV результата: `run_<время>/quegan_yu_detail.csv`, `quegan_yu_summary.csv`, `merlin_detail.csv`, `merlin_summary.csv`.

## Пределы интерпретации

- На текущих снимках `sentinel-1-rtc` остаток спекла в однородных зонах имеет автокорреляцию лага 1 в диапазоне `0.67..0.76` (0.92 на горной сцене `mountain`), тогда как порог Судьи 1 использует `rho_s = 0.38`. Поэтому пространственные и нейросетевые фильтры часто получают `OVER_SMOOTH` или `IDENTITY_DEGEN` по Судье 1.
- Сцена `water` содержит сильный сезонный сдвиг между `spring` (`mean ≈ 0.0128`) и `summer` (`mean ≈ 0.2251`), что резко завышает межсезонную оценку `judge2_rmse_pct`.
- Sweep MERLIN исследует только инференс готовых весов (`patch_size`, `overlap`) и не эквивалентен переобучению с другим размером окна.
