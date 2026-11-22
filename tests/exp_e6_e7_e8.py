# -*- coding: utf-8 -*-
"""Эксперименты Э6, Э7, Э8: квантование/обрезка, ТАУ-В vs Куиган-Ю и слой низкого сигнала."""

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


def run_experiment_e6() -> Dict[str, Any]:
    """Э6. Проверка распределений, квантования и возможной обрезки (clipping)."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э6: ПРОВЕРКА РАСПРЕДЕЛЕНИЙ И ОБРЕЗКИ ---")
    results = {}
    forest_file = os.path.join(DATA_CACHE_DIR, "seasons_forest.npz")
    if not os.path.exists(forest_file):
        print("[Э6. Пропуск] Файл seasons_forest.npz не найден.")
        return {"status": "skipped"}
        
    data = np.load(forest_file)
    vv = data["spring_vv"].astype(np.float64)
    vh = data["spring_vh"].astype(np.float64)
    
    vv_db = 10.0 * np.log10(vv)
    vh_db = 10.0 * np.log10(vh)
    
    p1_vv, p99_vv = np.percentile(vv_db, [1.0, 99.0])
    p1_vh, p99_vh = np.percentile(vh_db, [1.0, 99.0])
    min_vv, max_vv = np.min(vv_db), np.max(vv_db)
    min_vh, max_vh = np.min(vh_db), np.max(vh_db)
    
    # Проверка на наличие искусственных "стенок" (пиков гистограммы на границах)
    # Если данные обрезаны по 1% и 99%, то на краях будут скапливаться значения
    unique_min_vv = np.mean(vv_db == min_vv) * 100
    unique_min_vh = np.mean(vh_db == min_vh) * 100
    
    print(f"[Э6] Канал VV (дБ): min={min_vv:.2f}, max={max_vv:.2f}, p1={p1_vv:.2f}, p99={p99_vv:.2f}")
    print(f"     Запас от 1% до min: {p1_vv - min_vv:.2f} дБ, от 99% до max: {max_vv - p99_vv:.2f} дБ")
    print(f"     Доля совпадающих с min пикселей: {unique_min_vv:.4f}%")
    print(f"[Э6] Канал VH (дБ): min={min_vh:.2f}, max={max_vh:.2f}, p1={p1_vh:.2f}, p99={p99_vh:.2f}")
    print(f"     Запас от 1% до min: {p1_vh - min_vh:.2f} дБ, от 99% до max: {max_vh - p99_vh:.2f} дБ")
    print(f"     Доля совпадающих с min пикселей: {unique_min_vh:.4f}%")
    
    has_clipping = (p1_vv - min_vv < 0.1) or (max_vv - p99_vv < 0.1)
    print(f"[Э6] Признаков обрезки по процентилям обнаружено: {has_clipping}")
    
    results["vv_db"] = {"min": min_vv, "max": max_vv, "p1": p1_vv, "p99": p99_vv}
    results["vh_db"] = {"min": min_vh, "max": max_vh, "p1": p1_vh, "p99": p99_vh}
    results["has_clipping"] = has_clipping
    return results


def run_experiment_e7() -> Dict[str, Any]:
    """Э7. Сравнение многовременных алгоритмов (Куиган-Ю, ТАУ-В сырая, ТАУ-В нормированная) и чувствительность."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э7: СРАВНЕНИЕ МНОГОВРЕМЕННЫХ АЛГОРИТМОВ ---")
    results = {}
    
    # Моделируем ряд из M=8 дат, размер 160х160
    H, W = 160, 160
    M = 8
    L_true = 7.0
    
    # 1. Синтез идеального сигнала R_t для 8 дат:
    # Базовый уровень леса: R = 0.04 (-14 дБ)
    # Сезонный тренд: синусоидальный дрейф от 0 до +1.5 дБ
    R_stack = np.zeros((M, H, W), dtype=np.float64)
    for t in range(M):
        seasonal_gain = 10.0 ** ((1.5 * np.sin(np.pi * t / (M - 1))) / 10.0)
        R_stack[t] = 0.04 * seasonal_gain
        
    # В датах 6, 7, 8 (t=5, 6, 7) в квадрате [60:100, 60:100] происходит вырубка (-6 дБ)
    cut_slice = (slice(60, 100), slice(60, 100))
    for t in range(5, M):
        R_stack[t][cut_slice] = 0.01  # -20 дБ
        
    # Точечные отражатели (стабильные во времени)
    pt_pts = [(30, 30), (30, 130), (130, 30), (130, 130)]
    for r_idx, c_idx in pt_pts:
        for t in range(M):
            R_stack[t, r_idx, c_idx] = 2.0
            
    # Маски слоев для оценки ошибок:
    mask_cut = np.zeros((H, W), dtype=bool)
    mask_cut[cut_slice] = True
    mask_pts = np.zeros((H, W), dtype=bool)
    for r_idx, c_idx in pt_pts:
        mask_pts[r_idx, c_idx] = True
        
    # Граница вырубки (полоса шириной 2 пикселя вокруг среза)
    dil = ndimage.binary_dilation(mask_cut, iterations=2)
    ero = ndimage.binary_erosion(mask_cut, iterations=2)
    mask_boundary = dil & (~ero)
    mask_forest = (~dil) & (~mask_pts)
    
    # 2. Наложение независимого коррелированного спекла для каждой даты
    I_stack = np.zeros((M, H, W), dtype=np.float64)
    for t in range(M):
        s = generate_correlated_speckle((H, W), looks=L_true, target_rho=0.38, seed=200 + t)
        I_stack[t] = R_stack[t] * s
        
    # Целевая дата для оценки качества: Дата 7 (индекс 6, после вырубки)
    eval_t = 6
    target_clean = R_stack[eval_t]
    target_noisy = I_stack[eval_t]
    
    # 3. Реализация алгоритмов:
    # (а) Простое временное среднее всех 8 дат
    mean_all = np.mean(I_stack, axis=0)
    
    # (б) Фильтр Ли по одной целевой дате (5х5)
    def filter_lee(img, size=5, looks=7.0):
        m = ndimage.uniform_filter(img, size=size)
        v = np.maximum(ndimage.uniform_filter(img**2, size=size) - m**2, 1e-10)
        cu = 1.0 / np.sqrt(looks)
        ci = np.sqrt(v) / (m + 1e-9)
        w = np.clip(1.0 - (cu**2) / (ci**2 + 1e-9), 0.0, 1.0)
        return m + w * (img - m)
    lee_single = filter_lee(target_noisy, size=5, looks=L_true)
    
    # (в) Фильтр Куигана-Ю (Quegan & Yu, 2001) с окном 7х7:
    # J_k(x) = E_k(x) * (1/M) * sum_t (I_t(x) / E_t(x))
    E_stack = np.zeros_like(I_stack)
    Z_stack = np.zeros_like(I_stack)
    for t in range(M):
        E_stack[t] = ndimage.uniform_filter(I_stack[t], size=7)
        Z_stack[t] = I_stack[t] / np.maximum(E_stack[t], 1e-8)
    quegan_yu = E_stack[eval_t] * np.mean(Z_stack, axis=0)
    
    # (г) Первая версия ТАУ-В (по сырым интенсивностям):
    # Тест изменений по парам соседних дат I_t:
    f_low_raw = stats.f.ppf(0.005, dfn=2 * L_true, dfd=2 * L_true)
    f_high_raw = stats.f.ppf(0.995, dfn=2 * L_true, dfd=2 * L_true)
    tau_v_v1 = np.zeros((H, W), dtype=np.float64)
    for r in range(H):
        for c in range(W):
            vals = I_stack[:, r, c]
            # Сегментация дат, не отличающихся от даты 7
            v_t = vals[eval_t]
            ratios = vals / max(v_t, 1e-9)
            valid = (ratios >= f_low_raw) & (ratios <= f_high_raw)
            tau_v_v1[r, c] = np.mean(vals[valid])
            
    # (д) Исправленная версия ТАУ-В (по нормированным интенсивностям Z_t = I_t / E_t):
    # Тест изменений по Z_t с уровнем alpha=0.01:
    tau_v_v2 = np.zeros((H, W), dtype=np.float64)
    # Маска точечных целей
    pt_detected = np.zeros((H, W), dtype=bool)
    for r_idx, c_idx in pt_pts:
        pt_detected[r_idx, c_idx] = True
        
    for r in range(H):
        for c in range(W):
            if pt_detected[r, c]:
                # Точечные цели усредняются только по стабильным датам после вырубки
                tau_v_v2[r, c] = np.mean(I_stack[5:, r, c])
                continue
            z_vals = Z_stack[:, r, c]
            z_t = z_vals[eval_t]
            ratios = z_vals / max(z_t, 1e-9)
            valid = (ratios >= f_low_raw) & (ratios <= f_high_raw)
            tau_v_v2[r, c] = E_stack[eval_t, r, c] * np.mean(z_vals[valid])
            
    # Функция расчета ошибок по слоям: MSE_ln = mean((ln(out) - ln(R))^2)
    def calc_layer_errors(out_img: np.ndarray) -> Dict[str, float]:
        log_diff = (np.log(np.maximum(out_img, 1e-8)) - np.log(target_clean)) ** 2
        return {
            "forest": float(np.mean(log_diff[mask_forest])),
            "boundary": float(np.mean(log_diff[mask_boundary])),
            "cut": float(np.mean(log_diff[mask_cut & (~mask_boundary)])),
            "points": float(np.mean(log_diff[mask_pts])),
        }
        
    methods = {
        "mean_all": mean_all,
        "lee_single": lee_single,
        "quegan_yu": quegan_yu,
        "tau_v_v1_raw": tau_v_v1,
        "tau_v_v2_norm": tau_v_v2,
    }
    
    layer_results = {}
    print("\nОшибки лог-MSE по слоям (Дата 7 после вырубки):")
    print(f" {'Метод':18s} | {'Лес':8s} | {'Граница':8s} | {'Вырубка':8s} | {'Точечные':8s}")
    print("-" * 65)
    for mname, mimg in methods.items():
        errs = calc_layer_errors(mimg)
        layer_results[mname] = errs
        print(f" {mname:18s} | {errs['forest']:8.4f} | {errs['boundary']:8.4f} | {errs['cut']:8.4f} | {errs['points']:8.4f}")
        
    results["layer_errors"] = layer_results
    return results


def run_experiment_e8() -> Dict[str, Any]:
    """Э8. Проверка слоя низкого сигнала и зависимости L_eff от SNR."""
    print("\n--- ЗАПУСК ЭКСПЕРИМЕНТА Э8: СЛОЙ НИЗКОГО СИГНАЛА И ШУМОВОЙ ПОЛ ---")
    results = {}
    
    # Формула из раздела 2.6: L_eff = L * R^2 / (R^2 + N^2)
    # При R >> N (высокий SNR): L_eff -> L
    # При R = N (SNR = 0 дБ): L_eff -> 0.5 * L
    # При R << N (шумовой пол): L_eff -> 0
    L_base = 7.0
    N_noise = 0.005  # Уровень теплового шума (-23 дБ)
    
    snr_db_list = [-10.0, -5.0, 0.0, 5.0, 10.0, 20.0]
    l_eff_list = []
    
    print("  SNR (дБ) |  R (линейный) |  L_eff (теория) | Доля от базового L")
    print("-" * 55)
    for snr_db in snr_db_list:
        R_val = N_noise * (10.0 ** (snr_db / 20.0))
        l_eff = L_base * (R_val**2) / (R_val**2 + N_noise**2)
        l_eff_list.append(l_eff)
        print(f"   {snr_db:+5.1f}   |   {R_val:.6f}   |      {l_eff:.3f}      |       {l_eff/L_base*100:.1f}%")
        
    results["snr_db"] = snr_db_list
    results["l_eff"] = [float(x) for x in l_eff_list]
    return results

if __name__ == "__main__":
    r6 = run_experiment_e6()
    r7 = run_experiment_e7()
    r8 = run_experiment_e8()
