# -*- coding: utf-8 -*-
"""Комплексная программа проверки экспериментов Э1-Э8 из аналитического обзора
'Самокалибрующееся обесшумливание радиолокационных снимков' (версия 2 от 7 ноября 2026 г.).

Скептическая верификация математических утверждений, формул и эмпирических выводов:
- Э1: Калибровка тестов на стабильном лесу (отношение дат F(2L, 2L), детектор точечных целей)
- Э2: Согласованность Судьи 2 по разным датам (линейный vs логарифмический риск, ранг Кендалла)
- Э3: Монотонность исправленного индекса Морана и автокорреляции остатка D(Delta)
- Э4: Ранжирование метрик на реалистичном моделировании с известным Ground Truth
- Э5: Временная автокорреляция спекла и мелкой структуры между датами
- Э6: Проверка распределений и артефактов квантования/обрезки
- Э7: Сравнение ТАУ-В (сырая vs нормированная), Куигана-Ю и чувствительность к соглашениям
- Э8: Слой низкого сигнала и падение L_eff от теплового шума
"""

from __future__ import annotations

import os
import sys
import math
import json
import time
from typing import Dict, List, Tuple, Any

import numpy as np
import scipy.ndimage as ndimage
import scipy.stats as stats
import scipy.special as special

# Настройка UTF-8 для консоли
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Каталоги
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CACHE_DIR = os.path.join(BASE_DIR, "data_cache")

def digamma(x: float) -> float:
    return float(special.digamma(x))

def polygamma(n: int, x: float) -> float:
    return float(special.polygamma(n, x))

def estimate_L_from_log_var(log_var: float) -> float:
    """Численное обращение тригамма-функции psi_1(L) = log_var для L in [0.5, 50.0]."""
    # psi_1(L) монотонно убывает с ростом L
    low, high = 0.5, 50.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        val = polygamma(1, mid)
        if val > log_var:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)

def generate_correlated_speckle(shape: Tuple[int, int], looks: float = 7.0, target_rho: float = 0.38, seed: int = 42) -> np.ndarray:
    """Генерирует пространственно коррелированный гамма-спекл через комплексное гауссово поле.
    
    1. Генерируется белый комплексный шум z ~ CN(0, 1) для L независимых взглядов.
    2. Каждый взгляд фильтруется ядром свертки для задания автокорреляции.
    3. Вычисляется интенсивность I_l = |z_l|^2 (экспоненциальный закон при L=1).
    4. Усредняются L некогерентных отсчетов: S = (1/L) sum_{l=1}^L I_l.
    """
    rng = np.random.default_rng(seed)
    H, W = shape
    n_looks = int(round(looks))
    
    # Ядро пространственной корреляции (окно Хэмминга / Гаусс)
    k_size = 5
    sigma = 0.95
    coords = np.arange(k_size) - k_size // 2
    g = np.exp(-coords**2 / (2 * sigma**2))
    kernel = np.outer(g, g)
    kernel /= np.sqrt(np.sum(kernel**2))
    
    speckle_accum = np.zeros(shape, dtype=np.float64)
    for _ in range(n_looks):
        re = rng.standard_normal((H, W))
        im = rng.standard_normal((H, W))
        re_filt = ndimage.convolve(re, kernel, mode='wrap')
        im_filt = ndimage.convolve(im, kernel, mode='wrap')
        intensity = re_filt**2 + im_filt**2
        speckle_accum += intensity
        
    speckle = speckle_accum / (2.0 * n_looks)
    speckle /= np.mean(speckle)  # E[S] = 1.0
    return speckle.astype(np.float32)

def compute_autocorr(arr: np.ndarray, shift: Tuple[int, int] = (0, 1)) -> float:
    """Вычисляет коэффициент автокорреляции Пирсона для заданного сдвига (dr, dc)."""
    dr, dc = shift
    H, W = arr.shape
    if dr == 0 and dc == 0:
        return 1.0
    y1 = arr[:H-dr if dr > 0 else H, :W-dc if dc > 0 else W]
    y2 = arr[dr:, dc:]
    m1, m2 = np.mean(y1), np.mean(y2)
    s1, s2 = np.std(y1), np.std(y2)
    if s1 < 1e-9 or s2 < 1e-9:
        return 0.0
    return float(np.mean((y1 - m1) * (y2 - m2)) / (s1 * s2))

def compute_moran_i(arr: np.ndarray) -> float:
    """Вычисляет классический индекс Морана с весами 4 ближайших соседей."""
    m = np.mean(arr)
    diff = arr - m
    s0 = np.sum(diff**2)
    if s0 < 1e-12:
        return 0.0
    
    # 4 соседа: сдвиги (0, 1), (1, 0)
    top_down = np.sum(diff[:-1, :] * diff[1:, :])
    left_right = np.sum(diff[:, :-1] * diff[:, 1:])
    W = 2 * (arr.shape[0] * (arr.shape[1] - 1) + (arr.shape[0] - 1) * arr.shape[1])
    N = arr.size
    I_val = (N / W) * (2.0 * (top_down + left_right)) / s0
    return float(I_val)

print("=" * 80)
print("ИССЛЕДОВАНИЕ И ВЕРИФИКАЦИЯ ЭКСПЕРИМЕНТОВ Э1 - Э8 (SAR DESPECKLING AUDIT)")
print("=" * 80)
