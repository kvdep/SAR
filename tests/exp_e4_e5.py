# -*- coding: utf-8 -*-
"""Эксперименты Э4 и Э5: проверка метрик на моделировании с известным Ground Truth и анализ орбит."""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple, Any

import numpy as np
import scipy.ndimage as ndimage
import scipy.stats as stats
import scipy.special as special

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
for p in [CURRENT_DIR, ROOT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments_eval_suite import (
    digamma, polygamma, estimate_L_from_log_var,
    generate_correlated_speckle, compute_autocorr, compute_moran_i,
    DATA_CACHE_DIR
)


def run_experiment_e4() -> Dict[str, Any]:
    """Э4. Проверка метрик на реалистичном моделировании с известной истиной (Ground Truth)."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э4: МОДЕЛИРОВАНИЕ С ИЗВЕСТНЫМ GROUND TRUTH ---")
    results = {}
    
    # 1. Генерация чистой синтетической сцены Ground Truth R (H=256, W=256)
    H, W = 256, 256
    R = np.zeros((H, W), dtype=np.float64)
    # Зона 1: Однородный темный фон (вода/лес)
    R[:] = 0.05
    # Зона 2: Однородная средняя область (поле)
    R[40:120, 40:120] = 0.15
    # Зона 3: Яркая текстурированная область
    y, x = np.mgrid[140:220, 40:120]
    R[140:220, 40:120] = 0.25 + 0.05 * np.sin(x / 6.0) * np.cos(y / 6.0)
    # Зона 4: Ступенчатые перепады (квадраты разной яркости)
    R[40:120, 140:220] = 0.35
    # Точечные отражатели
    pt_coords = [(30, 30), (30, 220), (220, 30), (220, 220), (128, 128)]
    for r_idx, c_idx in pt_coords:
        R[r_idx, c_idx] = 2.5
        
    L_true = 7.0
    shift_L = digamma(L_true) - np.log(L_true)
    psi1_L = polygamma(1, L_true)
    
    # Генерация 2 независимых копий спекла: I1 (вход) и I2 (независимое наблюдение для Судьи 2)
    S1 = generate_correlated_speckle((H, W), looks=L_true, target_rho=0.38, seed=42)
    S2 = generate_correlated_speckle((H, W), looks=L_true, target_rho=0.38, seed=142)
    I1 = (R * S1).astype(np.float64)
    I2 = (R * S2).astype(np.float64)
    
    # Реализация тестового набора фильтров
    def filter_lee(img, size=5, looks=7.0):
        m = ndimage.uniform_filter(img, size=size)
        v = np.maximum(ndimage.uniform_filter(img**2, size=size) - m**2, 1e-10)
        cu = 1.0 / np.sqrt(looks)
        ci = np.sqrt(v) / (m + 1e-9)
        w = np.clip(1.0 - (cu**2) / (ci**2 + 1e-9), 0.0, 1.0)
        return m + w * (img - m)
    
    filter_dict = {
        "raw": lambda x: x,
        "boxcar_3": lambda x: ndimage.uniform_filter(x, size=3),
        "boxcar_5": lambda x: ndimage.uniform_filter(x, size=5),
        "boxcar_7": lambda x: ndimage.uniform_filter(x, size=7),
        "boxcar_9": lambda x: ndimage.uniform_filter(x, size=9),
        "boxcar_15": lambda x: ndimage.uniform_filter(x, size=15),
        "median_3": lambda x: ndimage.median_filter(x, size=3),
        "median_5": lambda x: ndimage.median_filter(x, size=5),
        "median_7": lambda x: ndimage.median_filter(x, size=7),
        "gaussian_1": lambda x: ndimage.gaussian_filter(x, sigma=1.0),
        "gaussian_2": lambda x: ndimage.gaussian_filter(x, sigma=2.0),
        "lee_5": lambda x: filter_lee(x, size=5, looks=L_true),
        "lee_7": lambda x: filter_lee(x, size=7, looks=L_true),
        "oracle": lambda x: R.copy(),  # Идеальный оракул
    }
    
    fnames = list(filter_dict.keys())
    true_mse_ln = []
    judge2_mse_ln = []
    enl_vals = []
    epi_vals = []
    var_r_diff = []
    moran_abs = []
    ssi_vals = []
    
    # Однородная область для ENL (зона 1: 0:35, 0:35)
    patch_slice = (slice(5, 35), slice(5, 35))
    sobel_v = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_h = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    g_raw = np.abs(ndimage.convolve(I1, sobel_v)) + np.abs(ndimage.convolve(I1, sobel_h))
    sum_g_raw = np.sum(g_raw)
    std_raw = np.std(I1)
    mean_raw = np.mean(I1)
    
    for fn in fnames:
        filt = np.maximum(filter_dict[fn](I1), 1e-8)
        
        # 1. Истинная ошибка лог-MSE (Ground Truth доступен только в эксперименте!)
        err_true = np.mean((np.log(filt) - np.log(R)) ** 2)
        true_mse_ln.append(err_true)
        
        # 2. Судья 2 (без эталона, только через вторую шумную копию I2)
        # MSE_ln_est = mean[(ln(I2) - ln(filt) - shift_L)^2] - psi_1(L)
        err_j2 = np.mean((np.log(I2) - np.log(filt) - shift_L) ** 2) - psi1_L
        judge2_mse_ln.append(err_j2)
        
        # 3. Устаревшие метрики:
        # ENL в однородном патче
        p = filt[patch_slice]
        enl_vals.append(float((np.mean(p)**2) / max(np.var(p), 1e-10)))
        
        # EPI
        g_filt = np.abs(ndimage.convolve(filt, sobel_v)) + np.abs(ndimage.convolve(filt, sobel_h))
        epi_vals.append(float(np.sum(g_filt) / max(sum_g_raw, 1e-10)))
        
        # |Var(r) - 1/L| (цель 1/L)
        r = I1 / filt
        var_r_diff.append(abs(float(np.var(r)) - (1.0 / L_true)))
        
        # |Moran(r)|
        moran_abs.append(abs(compute_moran_i(r)))
        
        # SSI
        ssi_vals.append(float((np.std(filt) / np.mean(filt)) / (std_raw / mean_raw)))
        
    # Исключаем оракула из расчета ранговой корреляции методов
    test_idxs = [i for i, fn in enumerate(fnames) if fn != "oracle"]
    true_ranks = [true_mse_ln[i] for i in test_idxs]
    
    tau_j2, p_j2 = stats.kendalltau(true_ranks, [judge2_mse_ln[i] for i in test_idxs])
    # Для ENL меньше ошибка должна соответствовать большему ENL -> проверяем корреляцию с -ENL
    tau_enl, p_enl = stats.kendalltau(true_ranks, [-enl_vals[i] for i in test_idxs])
    tau_epi, p_epi = stats.kendalltau(true_ranks, [-epi_vals[i] for i in test_idxs])
    tau_var_r, p_var_r = stats.kendalltau(true_ranks, [var_r_diff[i] for i in test_idxs])
    tau_moran, p_moran = stats.kendalltau(true_ranks, [moran_abs[i] for i in test_idxs])
    tau_ssi, p_ssi = stats.kendalltau(true_ranks, [ssi_vals[i] for i in test_idxs])
    
    print("\n[Э4] Результаты ранговой корреляции метрик с ИСТИННОЙ ОШИБКОЙ (tau Кендалла):")
    print(f"  Судья 2 (MSE_ln без эталона):  tau = {tau_j2:+.4f} (p = {p_j2:.2e})  <- СОВПАДЕНИЕ РЕЙТИНГА")
    print(f"  -ENL (чем больше, тем лучше):   tau = {tau_enl:+.4f} (p = {p_enl:.2e})")
    print(f"  -EPI (сохранение контуров):     tau = {tau_epi:+.4f} (p = {p_epi:.2e})")
    print(f"  |Var(r) - 1/L|:                 tau = {tau_var_r:+.4f} (p = {p_var_r:.2e})")
    print(f"  |Moran(r)| (старая цель 0):     tau = {tau_moran:+.4f} (p = {p_moran:.2e})")
    print(f"  SSI (подавление спекла):        tau = {tau_ssi:+.4f} (p = {p_ssi:.2e})")
    
    # 4. Проверка калибровки Судьи 1 на оракуле (H0 верна)
    # На оракуле r = I1 / R = S1 (чистый спекл).
    # Проверяем выборочную дисперсию логарифма остатка при разных размерах выборки N:
    print("\n[Э4. Калибровка Судьи 1 на Оракуле] Проверка дисперсии лог-остатка:")
    oracle_log_r = np.log(I1 / R)
    for sample_n in [1000, 10000, 65536]:
        sub = oracle_log_r.flat[:sample_n]
        v_sub = np.var(sub)
        # Доверительный интервал хи-квадрат для дисперсии:
        ci_low = v_sub * (sample_n - 1) / stats.chi2.ppf(0.995, df=sample_n - 1)
        ci_high = v_sub * (sample_n - 1) / stats.chi2.ppf(0.005, df=sample_n - 1)
        contains_theory = (ci_low <= psi1_L <= ci_high)
        half_width = 0.5 * (ci_high - ci_low)
        print(f"  N={sample_n:5d}: Var(ln r)={v_sub:.5f}, 99% ДИ=[{ci_low:.5f}, {ci_high:.5f}], полуширина=+/-{half_width:.5f}, истина psi_1={psi1_L:.5f} входит: {contains_theory}")
        
    results["tau_judge2"] = float(tau_j2)
    results["tau_enl"] = float(tau_enl)
    results["tau_epi"] = float(tau_epi)
    results["tau_var_r"] = float(tau_var_r)
    results["tau_moran"] = float(tau_moran)
    return results


def run_experiment_e5() -> Dict[str, Any]:
    """Э5. Проверка временной корреляции мелкой структуры между датами."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э5: ВРЕМЕННАЯ КОРРЕЛЯЦИЯ СТРУКТУРЫ ---")
    results = {}
    forest_file = os.path.join(DATA_CACHE_DIR, "seasons_forest.npz")
    if not os.path.exists(forest_file):
        print("[Э5. Пропуск] Файл seasons_forest.npz не найден.")
        return {"status": "skipped"}
        
    data = np.load(forest_file)
    seasons = ["winter", "spring", "summer", "autumn"]
    
    # Вычисляем поля мелкой структуры: log(I_t) - log(uniform_filter(I_t, 9))
    struct_maps = {}
    for s in seasons:
        arr = data[f"{s}_vv"].astype(np.float64)
        m = ndimage.uniform_filter(arr, size=9)
        struct_maps[s] = np.log(arr) - np.log(np.maximum(m, 1e-8))
        
    corr_matrix = {}
    print("Корреляция мелкой структуры (лог-отношение к среднему 9х9):")
    for i in range(len(seasons)):
        for j in range(i + 1, len(seasons)):
            s1, s2 = seasons[i], seasons[j]
            c = float(np.corrcoef(struct_maps[s1].flat, struct_maps[s2].flat)[0, 1])
            corr_matrix[f"{s1}_{s2}"] = c
            print(f"  Пара {s1:6s} - {s2:6s}: corr = {c:+.4f}")
            
    results["corr_matrix"] = corr_matrix
    return results

if __name__ == "__main__":
    r4 = run_experiment_e4()
    r5 = run_experiment_e5()
