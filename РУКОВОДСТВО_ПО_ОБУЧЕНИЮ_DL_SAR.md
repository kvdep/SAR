# Руководство по переобучению и верификации нейросетевых фильтров SAR

Документ предназначен для агента/оператора, который контролирует полное переобучение 13 нейросетевых моделей проекта после исправления математических, граничных, нормировочных и метрических ошибок.

Все текущие файлы `.pth` в каталоге `HTML Визуализация/веса/` обучены **до** внесения перечисленных ниже исправлений (с усечением `p99.5`, некоррелированным спеклом и на смешанной выборке `all_scenes`), поэтому подлежат обязательному переобучению с флагом `--force`.

---

## 1. Критические изменения, влияющие на обучение и инференс

1. **Нормирование входа (масштабная эквивариантность)**:
   - Усечение по квантилю `p99.5` полностью удалено из инференса (`_run_dl_tiled` в `HTML Визуализация/код/filters_suite.py`) и циклов обучения (`train_all_model_weights.py`, `train_literature_315_weights.py`).
   - Входы нормируются только на среднюю интенсивность `mean(y)` с сохранением линейного масштаба на выходе (`ScaleErr -> 0`).

2. **Нулевая дисперсия и константный вход (`_zero_var_residual_gate`)**:
   - В `HTML Визуализация/код/models.py` для всех 14 классов нейросетей добавлен гейт `gate = var_z / (var_z + 1e-4)` на остаточную ветку в лог-пространстве (где `y > 0`, `log_y = log(clamp(y, min=1e-6))`, `x_hat = exp(log_y - gate * delta)` или эквивалентно с `+`).
   - Слой не меняет имена параметров (`state_dict`), но гарантирует нулевую ошибку на однородном положительном константном сигнале (`ConstErr = 0.0000`) вместо усиления шума округления слоями `InstanceNorm`/`GroupNorm`.

3. **Исправленные архитектуры в `HTML Визуализация/код/models.py`**:
   - **`MERLIN_ResUNet_Deep` (`mer_res`, `merlin_resunet_deep.pth`)**: ранее модуль `self.dec_res1` был объявлен в `__init__`, но не вызывался в `forward`. Теперь `d1 = self.dec_res1(torch.cat([d1, e1], dim=1))` включён в граф перед `self.out_conv(d1)`. Старые веса `merlin_resunet_deep.pth` имеют необученные параметры для нового графа и **непригодны** для оценки.
   - **`SAR_ResNet` (`resnet`, `sar_resnet_vitale.pth`)**: переведён из линейной аддитивной формы `y - net(y)` в строгий log-residual (`exp(log_y - gate * delta)`). Старые веса вызывают `RATIO_EXPLODE` на реальных сценах.

4. **Исправленные функции потерь и самообучения**:
   - **`gamma_mle` (`sar_merlin_gammamle.pth`)**: исправлена ошибка таргета (исправлена ссылка на целевую амплитуду/интенсивность `by_f`).
   - **`_multitemporal_quegan_target`**: исправлен двойной учёт целевой даты при построении псевдо-референса.
   - **`blindspot_gamma` (`sar_merlin_blindspot.pth`)**: маска слепой зоны расширена с 1 пикселя до 2-пиксельного кольца (`ring=2`), так как PSF Sentinel-1 IW GRD имеет лаг-1 автокорреляцию `rho(1) ~ 0.386` и 1-пиксельный blindspot напрямую пропускает спекл.
   - **`GR2R-Gamma` (`SAR_NAFNet`, `sar_nafnet_gr2r.pth`)**: коэффициент расщепления гамма-спеклов `alpha_split` увеличен с `0.15` до `0.25` (при `L = 4.4`: `k1 = 1.10`, `k2 = 3.30`, распределение `Beta(1.10, 3.30)`), добавлены MSE + NLL + bias-penalty; расчёт пропускает патчи с нулевой дисперсией.
   - **`RPN-Trigamma` (`SAR_RPN_ConvNeXt`, `sar_rpn_trigamma.pth`)**: добавлена `40%` аугментация составным числом луков Gamma, штраф сохранения константы и штраф на смещение среднего (bias penalty).

5. **Реалистичный синтетический спекл Sentinel-1 IW GRD**:
   - `generate_correlated_s1_speckle(shape, looks=4.4)` в `train_all_model_weights.py` моделирует базовый гамма-шум с формой `L_0 = L * 0.2910 = 1.2804` и пространственную свёртку сепарабельным ядром `[0.148, 0.704, 0.148]`. Итог: `L_eff = 4.4`, `rho(1) ~ 0.386`, целевая дисперсия `psi_1(4.4) = 0.2564148`.

6. **Отсутствие `vv_gt`/`vh_gt` и маскирование `nodata`**:
   - На всех 8 сценах (`benevento`, `rome`, `serre_poncon`, `forest`, `city`, `water`, `desert`, `mountain`) референсов `vv_gt`/`vh_gt` **не существует** (`gt = None`).
   - В сценах `water` (`spring`: 71.47% `<= 1e-5`), `rome` (`winter`: 36.09%, `summer`: 36.91%), `mountain` (`autumn`: 4.02%) заливка `nodata = 1e-6` отфильтровывается при нарезке обучающих патчей (`<= 1e-5`) и при вычислении метрик через `build_valid_sar_mask`.

---

## 2. Таблица всех 13 нейросетевых весов `.pth`

| `filter_id` | Класс (`models.py`) | Файл весов (`HTML Визуализация/веса/`) | Скрипт | Loss | Batch / Эпохи | Статус текущих весов |
|---|---|---|---|---|---|---|
| `resnet` | `SAR_ResNet` | `sar_resnet_vitale.pth` | `train_all_model_weights.py` | `charbonnier` (`lr=0.0012`) | `8` / `20` | Сломаны (смена архитектуры в log-residual) |
| `mer_dense` | `SAR_MERLIN_CNN` | `sar_merlin_cnn.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0010`) | `8` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `mer_cbam` | `MERLIN_AttnUNet_CBAM` | `merlin_attnunet_cbam.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0010`) | `8` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `mer_res` | `MERLIN_ResUNet_Deep` | `merlin_resunet_deep.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0008`) | `8` / `20` | Сломаны (`dec_res1` ранее не входил в граф) |
| `mer_base` | `MERLIN_UNet_Base` | `merlin_unet_base.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0010`) | `8` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `mer_blind` | `SAR_MERLIN_BlindSpot_Legacy` | `sar_merlin_blindspot.pth` | `train_all_model_weights.py` | `blindspot_gamma` (`lr=0.0010`) | `8` / `25` | Сломаны (1-px blindspot пропускал PSF) |
| `mer_gammamle` | `MERLIN_Scale_Study(36, 6)` | `sar_merlin_gammamle.pth` | `train_all_model_weights.py` | `gamma_mle` (`lr=0.0010`) | `8` / `20` | Сломаны (ошибка таргета до фикса) |
| `mer_extremedeep` | `MERLIN_Scale_Study(48, 10)` | `sar_merlin_extremedeep.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0008`) | `8` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `restormer` | `SAR_Restormer_V2` | `sar_restormer_v2.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0008`) | `4` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `yolo26_s` | `SAR_YOLO26(32, 3)` | `sar_yolo26_small.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0015`) | `8` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `yolo26_n` | `SAR_YOLO26(16, 2)` | `sar_yolo26_nano.pth` | `train_all_model_weights.py` | `unbiased_sar` (`lr=0.0020`) | `8` / `20` | Устарели (`p99.5`, старый спекл, утечка) |
| `gr2r_gamma` | `SAR_NAFNet` | `sar_nafnet_gr2r.pth` | `train_literature_315_weights.py` | `GR2R-Gamma (alpha=0.25)` | `16` / `40` | Сломаны (`alpha_split=0.15 -> 0.25`, `p99.5`) |
| `rpn_trigamma` | `SAR_RPN_ConvNeXt` | `sar_rpn_trigamma.pth` | `train_literature_315_weights.py` | `RPN-Trigamma (40% aug)` | `16` / `60` | Сломаны (не было 40% aug и штрафа bias) |

---

## 3. Протокол обучения без утечки тестовых данных

### Режим по умолчанию (строгий zero-leakage)
`--data-mode synthetic_correlated` обучает все модели только на синтетических структурах с реалистичным коррелированным спеклом Sentinel-1 (`generate_correlated_s1_speckle`). Тестовые 8 сцен при этом не открываются вообще.

### Режим кросс-валидации на реальных сценах (`fold_a` / `fold_b`)
Если требуется обучение на реальных патчах Sentinel-1 (например, для самообучения `GR2R-Gamma` / `RPN-Trigamma` или дообучения без `all_scenes` утечки), разделение фиксировано в `FOLD_A_TRAIN` и `FOLD_B_TRAIN` (по 4 сцены в каждом фолде; множества не пересекаются):
- Модель, обученная на `--data-mode fold_a`, оценивается строго на 4 тестовых сценах фолда B.
- Модель, обученная на `--data-mode fold_b`, оценивается строго на 4 тестовых сценах фолда A.
- Использование `--data-mode all_scenes` для финальных бенчмарковых весов **запрещено**.

### Точные команды запуска переобучения (из корня `SAR/`)

1. Блок 11 моделей (MERLIN / ResNet / Restormer / YOLO26):
```powershell
python train_all_model_weights.py --force --data-mode synthetic_correlated --num-patches 1200
```
*(Для быстрого диагностического прогона на 2–3 эпохи перед полным обучением используйте `--epochs 2 --num-patches 200`, после чего запустите полный прогон без `--epochs`.)*

2. Блок самообучения из 315 статей (`gr2r_gamma` и `rpn_trigamma`):
```powershell
python train_literature_315_weights.py --data-mode synthetic_correlated --num-patches 2000
```
*(Скрипт перезаписывает `sar_nafnet_gr2r.pth` и `sar_rpn_trigamma.pth` безусловно; флаг `--only-gr2r` обучает только `GR2R-Gamma`.)*

*(Для проверки на реальном SAR без утечки используйте поочерёдно `--data-mode fold_a` и `--data-mode fold_b`, сохраняя промежуточные `.pth` в подкаталоги фолдов перед кросс-оценкой.)*

---

## 4. Метрики контроля во время и сразу после обучения

Модель **не принимается** и требует корректировки гиперпараметров (`lr`, веса регуляризации bias/variance), если после обучения выполняется хотя бы одно из условий:

1. **Пробой дисперсии отношения или смещение яркости**:
   - `|judge1_bias_db| > 0.25` дБ (или `|vh_bias_db| > 0.25` дБ) -> коллапс яркости / `BIAS_FAIL`.
   - `RATIO_EXPLODE` на любой из 8 сцен или `var_ln_r > 2.5 * psi_1(4.4)` -> потеря устойчивости на ярких/граничных патчах.
2. **Вырождение в тождественный оператор (`IDENTITY_DEGEN`)**:
   - `var_ln_r < 0.05 * psi_1(4.4)` и `enl_filtered <= 1.15 * enl_raw`.
   - Для `mer_gammamle`, `resnet`, `mer_blind` проверять снижение `var_ln_r` к `psi_1(4.4) = 0.2564` при `|d_rho| <= 0.15`.
3. **Нарушение базовых математических инвариантов (проверять до запуска 8-сценового бенчмарка)**:
   - `ConstErr > 1e-4` на константном тензоре `0.25 * ones`.
   - `ScaleErr > 2e-2` при масштабировании входа в `25.0x`.
   - Циклические артефакты на границах тайлов (швы в `PatchInference` или утечка через противоположный край).

Непрерывная целевая метрика Судьи 1: `judge1_score` в `[0, 1]` (вместо бинарного подсчёта `PASS`; ничьи дискретных статусов по сценам обозначаются как `"MIXED"` без произвольного выбора лучшего/худшего статуса).

---

## 5. Пайплайн полной пересборки проекта после переобучения

Выполнять строго в указанном порядке из каталога `c:\Users\jack_\MAIN\ВУЗ\ВТСК\SAR`:

1. **Юнит-тесты и регрессия инвариантов**:
```powershell
python -m unittest discover -s tests -t . -v
```
Должно пройти 100% тестов без `SKIP` и `FAIL`.

2. **Полный 8-сценовый бенчмарк всех 49 методов (`VV` + `VH` + `judge1_score` + маскирование nodata)**:
```powershell
python run_full_multi_scene_eval.py
```
Обновляет `all_scenes_eval_results.json` и `overall_average_eval_results.json`.

3. **Экстремальные абляции гиперпараметров и консолидация лучших конфигураций**:
```powershell
python "HTML Визуализация/код/experiments/run_filter_ablation.py"
python "HTML Визуализация/код/experiments/run_extra_methods_ablation.py"
python "HTML Визуализация/код/experiments/run_remaining_methods_ablation.py"
python "HTML Визуализация/код/experiments/run_literature_315_ablation_and_bench.py"
python "HTML Визуализация/код/experiments/consolidate_all_ablation_best.py"
```
Консолидация обновляет `all_42_methods_best.csv` и `all_42_methods_best.json` с `MIXED`-агрегацией, `default_judge1_score` и `best_judge1_score`.

4. **Пересборка интерактивного HTML-визуализатора**:
```powershell
python "HTML Визуализация/код/build_full_benchmark.py"
```
Генерирует обновлённый `HTML Визуализация/html/index.html` и бандлы `data*.js` (версия кэша метрик `v4`).

5. **Обновление Excel-отчёта и Google Sheets**:
```powershell
python export_local_excel.py
python execute_sheet_update.py
```
Удаляет устаревшие вкладки из `LEGACY_GT_SHEET_TITLES` (с ложной пометкой `(GT)`) и записывает 22-колоночные таблицы со скорами `judge1_score`, `vh_judge1_score` и `vh_bias_db`.
