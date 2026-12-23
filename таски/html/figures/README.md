# Папка `таски/html/figures`

Хранит только готовые PNG-иллюстрации для `SARDenoising.html` (размер каждого файла < 800 КБ для прямой загрузки в Outline через `import_html.py`). Скрипты, кэши и временные файлы здесь не хранятся.

- `fig01_ratio_and_speckle_physics.png` — реальный фрагмент `forest` (орбита 65 DESC): Raw VV, многовременная очистка, чистый остаток и остаток пересглаживания Boxcar 21×21.
- `fig02_scene_noise_passport.png` — паспорт шума 8 единоорбитных полигонов (`L_est` и `ρ_S(1)`).
- `fig03_single_vs_multitemp_49_benchmark.png` — 48 методов в координатах Судья 2 vs Судья 1 и топ-12 методов `PASS` (VV и VH).
- `fig04_metric_paradox_49.png` — сравнение ENL, EPI и знаковой невязки `Δρ` с риском Судьи 2.
- `fig05_per_scene_heatmap.png` — посценная матрица VV RMSE (%) и прохождения Судьи 1 на 8 полигонах.
- `fig06_rabasar_ablation_and_denoisers.png` — глубокая абляция RABASAR (30 конфигураций, 0% утечки): скор `S1` и контраст гари `Fire VH CNR`.
- `fig07_seasonal_coldstart_curves.png` — теория и эмпирика холодного старта LOO и `loo_light` (`forest`, 2024).
- `fig08_annual_uptime_modes.png` — доля дней года на полных оборотах `M >= 8` (S1A 12д vs S1A+S1C 6д).
- `fig09_phenology_2023_vs_2024.png` — фенология `forest` 2023 vs 2024: SAR `VH/VV`, погодный выброс `2024-09-23` и облачные окна Sentinel-2.
