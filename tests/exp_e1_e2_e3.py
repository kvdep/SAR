# -*- coding: utf-8 -*-
"""Эксперименты Э1, Э2, Э3: калибровка тестов, согласованность Судьи 2 и монотонность автокорреляции."""

from __future__ import annotations

import os
import sys
import numpy as np
import scipy.ndimage as ndimage
import scipy.stats as stats
import scipy.special as special

# Добавление корня и папки тестов в путь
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


def run_experiment_e1() -> Dict[str, Any]:
    """Э1. Калибровка статистических тестов на чистом спекле и стабильном лесу."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э1: КАЛИБРОВКА СТАТИСТИЧЕСКИХ ТЕСТОВ ---")
    results = {}
    
    # 1.1. Проверка отношения двух независимых реализаций чистого спекла (Синтетика: H0 строго верна)
    L_true = 7.0
    N = 200000
    rng = np.random.default_rng(101)
    s1 = rng.gamma(shape=L_true, scale=1.0 / L_true, size=N).astype(np.float64)
    s2 = rng.gamma(shape=L_true, scale=1.0 / L_true, size=N).astype(np.float64)
    r = s1 / s2
    
    alpha = 0.01
    f_low = stats.f.ppf(alpha / 2.0, dfn=2 * L_true, dfd=2 * L_true)
    f_high = stats.f.ppf(1.0 - alpha / 2.0, dfn=2 * L_true, dfd=2 * L_true)
    
    rejections_syn = np.mean((r < f_low) | (r > f_high))
    print(f"[Э1. Синтетика] Тест отношения двух дат (L={L_true}, alpha={alpha}):")
    print(f"  Пороги F-закона: low={f_low:.4f} ({10*np.log10(f_low):+.2f} дБ), high={f_high:.4f} ({10*np.log10(f_high):+.2f} дБ)")
    print(f"  Фактическая доля отвержений H0: {rejections_syn * 100:.3f}% (теория: {alpha * 100:.2f}%)")
    results["synthetic_ratio_rejection_rate"] = float(rejections_syn)
    
    # 1.2. Проверка теста точечных отражателей на однородном фоне
    # Фон оценивается по N_eff отсчетам
    N_eff = 12
    alpha_t = 1e-4
    t_thresh = stats.f.ppf(1.0 - alpha_t, dfn=2 * L_true, dfd=2 * L_true * N_eff)
    bg_samples = rng.gamma(shape=L_true * N_eff, scale=1.0 / (L_true * N_eff), size=N).astype(np.float64)
    ratio_pt = s1 / bg_samples
    rejections_pt_syn = np.mean(ratio_pt > t_thresh)
    print(f"[Э1. Синтетика] Детектор точечных целей (alpha_t={alpha_t}, N_eff={N_eff}):")
    print(f"  Порог F-закона: {t_thresh:.3f} ({10*np.log10(t_thresh):+.2f} дБ)")
    print(f"  Фактическая доля ложных тревог: {rejections_pt_syn * 100:.5f}% (теория: {alpha_t * 100:.4f}%)")
    results["synthetic_point_rejection_rate"] = float(rejections_pt_syn)
    
    # 1.3. Проверка на реальных данных леса (если доступны)
    forest_file = os.path.join(DATA_CACHE_DIR, "seasons_forest.npz")
    if os.path.exists(forest_file):
        data = np.load(forest_file)
        # Сравниваем даты с близким фенологическим состоянием: spring (28 апр) и summer (28 июля)
        vv_sp = data["spring_vv"].astype(np.float64)
        vv_su = data["summer_vv"].astype(np.float64)
        
        # Оценка L по межквартильному размаху логарифма отношения
        log_ratio = np.log(vv_sp) - np.log(vv_su)
        # Исключаем явные изменения по краям распределения
        iqr = np.percentile(log_ratio, 75) - np.percentile(log_ratio, 25)
        # Для нормального закона IQR = 1.34896 * sigma, а Var(log_ratio) = 2 * psi_1(L)
        sigma_est = iqr / 1.34896
        var_est = (sigma_est ** 2) / 2.0
        L_real = estimate_L_from_log_var(var_est)
        
        f_low_r = stats.f.ppf(alpha / 2.0, dfn=2 * L_real, dfd=2 * L_real)
        f_high_r = stats.f.ppf(1.0 - alpha / 2.0, dfn=2 * L_real, dfd=2 * L_real)
        real_ratio = vv_sp / vv_su
        rejections_real = np.mean((real_ratio < f_low_r) | (real_ratio > f_high_r))
        
        print(f"[Э1. Реальный лес] Оценка L по паре дат (spring/summer): L = {L_real:.2f}")
        print(f"  Доля срабатываний теста изменений (alpha={alpha}): {rejections_real * 100:.2f}%")
        results["real_forest_L_est"] = float(L_real)
        results["real_forest_ratio_rejections"] = float(rejections_real)
    else:
        print("[Э1. Предупреждение] Файл seasons_forest.npz не найден, пропуск реального среза.")
        
    return results


def run_experiment_e2() -> Dict[str, Any]:
    """Э2. Согласованность Судьи 2 по разным независимым датам одной орбиты."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э2: СОГЛАСОВАННОСТЬ СУДЬИ 2 ---")
    results = {}
    
    forest_file = os.path.join(DATA_CACHE_DIR, "seasons_forest.npz")
    if not os.path.exists(forest_file):
        print("[Э2. Пропуск] Требуется seasons_forest.npz.")
        return {"status": "skipped"}
        
    data = np.load(forest_file)
    vv_target = data["spring_vv"].astype(np.float64)  # Целевая дата 1
    vv_ref1 = data["summer_vv"].astype(np.float64)    # Независимая дата 2 (лето)
    vv_ref2 = data["autumn_vv"].astype(np.float64)    # Независимая дата 3 (осень)
    
    # Набор тестируемых алгоритмов (пространственные с разной силой сглаживания)
    filters = {
        "raw": lambda x: x,
        "boxcar_3": lambda x: ndimage.uniform_filter(x, size=3),
        "boxcar_5": lambda x: ndimage.uniform_filter(x, size=5),
        "boxcar_7": lambda x: ndimage.uniform_filter(x, size=7),
        "boxcar_9": lambda x: ndimage.uniform_filter(x, size=9),
        "median_3": lambda x: ndimage.median_filter(x, size=3),
        "median_5": lambda x: ndimage.median_filter(x, size=5),
        "gaussian_1": lambda x: ndimage.gaussian_filter(x, sigma=1.0),
        "gaussian_2": lambda x: ndimage.gaussian_filter(x, sigma=2.0),
    }
    
    # Оценка L по паре дат target / ref1
    log_diff = np.log(vv_target) - np.log(vv_ref1)
    sigma_est = (np.percentile(log_diff, 75) - np.percentile(log_diff, 25)) / 1.34896
    L_est = estimate_L_from_log_var((sigma_est**2) / 2.0)
    psi1_L = polygamma(1, L_est)
    shift_L = digamma(L_est) - np.log(L_est)
    
    # Расчет оценок риска Судьи 2 (линейный и логарифмический) по датам ref1 и ref2
    risk_ref1_log = {}
    risk_ref2_log = {}
    risk_ref1_lin = {}
    risk_ref2_lin = {}
    
    for fname, ffunc in filters.items():
        filt = np.maximum(ffunc(vv_target), 1e-8)
        
        # Логарифмический вариант Судьи 2:
        # MSE_ln = mean[(ln(I2) - ln(I_hat) - shift)^2] - psi_1(L)
        err1_ln = (np.log(vv_ref1) - np.log(filt) - shift_L) ** 2
        risk_ref1_log[fname] = float(np.mean(err1_ln) - psi1_L)
        
        err2_ln = (np.log(vv_ref2) - np.log(filt) - shift_L) ** 2
        risk_ref2_log[fname] = float(np.mean(err2_ln) - psi1_L)
        
        # Линейный вариант Судьи 2:
        # MSE_lin = mean[(I2 - I_hat)^2] - mean[I2^2] / (L + 1)
        err1_lin = (vv_ref1 - filt) ** 2
        sub1 = np.mean(vv_ref1 ** 2) / (L_est + 1.0)
        risk_ref1_lin[fname] = float(np.mean(err1_lin) - sub1)
        
        err2_lin = (vv_ref2 - filt) ** 2
        sub2 = np.mean(vv_ref2 ** 2) / (L_est + 1.0)
        risk_ref2_lin[fname] = float(np.mean(err2_lin) - sub2)
        
    # Сравнение рангов (ранговая корреляция Кендалла tau)
    names = list(filters.keys())
    ranks_ref1_log = [risk_ref1_log[n] for n in names]
    ranks_ref2_log = [risk_ref2_log[n] for n in names]
    tau_log, p_log = stats.kendalltau(ranks_ref1_log, ranks_ref2_log)
    
    ranks_ref1_lin = [risk_ref1_lin[n] for n in names]
    ranks_ref2_lin = [risk_ref2_lin[n] for n in names]
    tau_lin, p_lin = stats.kendalltau(ranks_ref1_lin, ranks_ref2_lin)
    
    print(f"[Э2. Согласованность] L_est = {L_est:.2f}:")
    print(f"  Логарифмический Судья 2 (tau Кендалла между ref1 и ref2): tau = {tau_log:.4f} (p = {p_log:.2e})")
    print(f"  Линейный Судья 2 (tau Кендалла между ref1 и ref2):       tau = {tau_lin:.4f} (p = {p_lin:.2e})")
    
    results["L_est"] = L_est
    results["tau_log"] = float(tau_log)
    results["tau_lin"] = float(tau_lin)
    results["rankings_log_ref1"] = risk_ref1_log
    results["rankings_log_ref2"] = risk_ref2_log
    return results


def run_experiment_e3() -> Dict[str, Any]:
    """Э3. Монотонность исправленного индекса Морана и автокорреляции остатка."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э3: МОНОТОННОСТЬ АВТОКОРРЕЛЯЦИИ ОСТАТКА ---")
    results = {}
    
    # Синтезируем сцену с границами, кругом и точечными отражателями
    H, W = 300, 300
    R = np.ones((H, W), dtype=np.float32) * 0.10
    # Граница перепада
    R[100:200, 100:200] = 0.40
    # Точечные отражатели
    R[50, 50] = 3.0
    R[50, 250] = 4.0
    R[250, 50] = 3.5
    R[250, 250] = 5.0
    
    # Коррелированный спекл L=7, rho ~ 0.40
    S = generate_correlated_speckle((H, W), looks=7.0, seed=42)
    I = R * S
    
    # Автокорреляция самого спекла (опорное паспортное значение)
    rho_speckle = compute_autocorr(S, shift=(0, 1))
    moran_speckle = compute_moran_i(S)
    print(f"[Э3] Опорный спекл: автокорреляция rho(1)={rho_speckle:.4f}, Moran(S)={moran_speckle:.4f}")
    
    # Маска точечных отражателей
    pt_mask = R > 1.0
    valid_mask = ~pt_mask
    
    windows = [3, 5, 7, 9, 11, 15, 21, 27]
    d_autocorr_list = []
    moran_abs_list = []
    
    print(" Окно |   Moran(r)  | |Moran| (старая цель 0) | rho_r(1) | D = rho_r - rho_S (новая цель 0)")
    print("-" * 80)
    
    for w in windows:
        filt = ndimage.uniform_filter(I, size=w)
        r = I / np.maximum(filt, 1e-8)
        
        # Старый Moran по всему снимку
        moran_raw = compute_moran_i(r)
        moran_abs = abs(moran_raw)
        
        # Новый D(1) по пикселям без точечных отражателей
        # Для корректного расчета автокорреляции заменяем точечные цели на локальное среднее остатка
        r_clean = r.copy()
        r_clean[pt_mask] = 1.0
        rho_r = compute_autocorr(r_clean, shift=(0, 1))
        D = rho_r - rho_speckle
        
        d_autocorr_list.append(D)
        moran_abs_list.append(moran_abs)
        print(f"  {w:2d}  |   {moran_raw:+.4f}   |         {moran_abs:.4f}         |  {rho_r:.4f}  |             {D:+.4f}")
        
    # Проверка монотонности D и немонотонности |Moran|
    diffs_D = np.diff(d_autocorr_list)
    is_D_monotonic = bool(np.all(diffs_D >= -1e-4))
    
    diffs_moran = np.diff(moran_abs_list)
    is_moran_monotonic = bool(np.all(diffs_moran >= -1e-4) or np.all(diffs_moran <= 1e-4))
    
    print(f"\n[Э3] Вывод: D(Delta) монотонна: {is_D_monotonic}; |Moran| монотонна: {is_moran_monotonic}")
    results["windows"] = windows
    results["d_autocorr"] = [float(x) for x in d_autocorr_list]
    results["moran_abs"] = [float(x) for x in moran_abs_list]
    results["is_D_monotonic"] = is_D_monotonic
    results["is_moran_monotonic"] = is_moran_monotonic
    return results

if __name__ == "__main__":
    r1 = run_experiment_e1()
    r2 = run_experiment_e2()
    r3 = run_experiment_e3()
