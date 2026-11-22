# -*- coding: utf-8 -*-
"""Новые алгоритмы фильтрации радиолокационных изображений (SAR):
1. quegan_yu: Многовременной фильтр Квегана и Ю (Quegan & Yu 1998, 2001)
2. tau_v: Тест-адаптивное многовременное усреднение с нормировкой на локальное среднее (TAU-V)
3. tau_p: Пространственный адаптивный фильтр на основе гамма-расстояния Польцеля-Спокойного (TAU-P)
4. j_inv_lee: J-инвариантный фильтр Ли с исключением центрального пикселя 3x3 (J-Invariant Lee)
5. cascade_tau_v_p: Двухстадийный гибридный каскад многовременной и пространственной фильтрации

Все алгоритмы зарегистрированы в FilterRegistry с датой модификации 2026-11-09.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
import scipy.ndimage as ndimage

try:
    from .filter_registry import register_filter
except ImportError:
    from filter_registry import register_filter


# -----------------------------------------------------------------------------
# 1. МНОГОВРЕМЕННОЙ ФИЛЬТР КВЕГАНА И Ю (QUEGAN & YU, 1998/2001)
# -----------------------------------------------------------------------------

def _spatial_boxcar(img: np.ndarray, win: int = 7) -> np.ndarray:
    """Локальное пространственное среднее <I> с окном win x win."""
    k = np.ones((win, win), dtype=np.float64) / float(win * win)
    return np.maximum(ndimage.convolve(img.astype(np.float64), k, mode="reflect"), 1e-8)


def _apply_quegan_yu_1ch(
    img_current: np.ndarray,
    temporal_stack: Optional[np.ndarray] = None,
    win: int = 7
) -> np.ndarray:
    """Вычисляет многовременной фильтр Квегана-Ю для одного канала:
    I_hat_k = (<I_k> / M) * sum_{m=1}^M (I_m / <I_m>)
    где <I_m> - локальное пространственное среднее окна win x win.
    """
    img_c = np.maximum(img_current.astype(np.float64), 1e-8)
    mean_k = _spatial_boxcar(img_c, win=win)

    if temporal_stack is None or len(temporal_stack) <= 1:
        # При отсутствии временного стека: нормированная флуктуация по пространственным масштабам
        mean_wide = _spatial_boxcar(img_c, win=max(win * 2 + 1, 15))
        ratio_scale = img_c / mean_wide
        norm_avg = 0.5 * (img_c / mean_k + ratio_scale)
        return np.maximum(mean_k * norm_avg, 1e-8).astype(np.float32)

    M = len(temporal_stack)
    norm_sum = np.zeros_like(img_c, dtype=np.float64)

    for m in range(M):
        im_m = np.maximum(temporal_stack[m].astype(np.float64), 1e-8)
        mean_m = _spatial_boxcar(im_m, win=win)
        norm_sum += (im_m / mean_m)

    norm_avg = norm_sum / float(M)
    filt = mean_k * norm_avg
    return np.maximum(filt, 1e-8).astype(np.float32)


@register_filter(
    filter_id="quegan_yu",
    name="21. Quegan & Yu Multitemporal Filter (1998)",
    category="multitemp",
    default_kwargs={"win": 7},
    description="Многовременной фильтр Квегана-Ю: устраняет спекл фактором M дат без потери пространственного разрешения текущей даты.",
    last_modified="2026-11-09"
)
def filter_quegan_yu(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    win: int = 7,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_quegan_yu_1ch(vv, temporal_stack_vv, win=win)
    out_vh = _apply_quegan_yu_1ch(vh, temporal_stack_vh, win=win)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 2. ТЕСТ-АДАПТИВНОЕ МНОГОВРЕМЕННОЕ УСРЕДНЕНИЕ (TAU-V)
# -----------------------------------------------------------------------------

def _apply_tau_v_1ch(
    img_current: np.ndarray,
    temporal_stack: Optional[np.ndarray] = None,
    delta_thresh_db: float = 2.0,
    win: int = 7
) -> np.ndarray:
    """Вычисляет тест-адаптивный многовременной фильтр TAU-V:
    1. Нормировка Z_m = I_m / <I_m> для исключения сезонного радиометрического дрейфа.
    2. Детектирование изменений: проверка гипотезы стационарности между датой k и датой m:
       R_m = <I_k> / <I_m>. Если |10*log10(R_m)| <= delta_thresh_db, вес w_m = 1, иначе w_m = 0.
    3. Итоговая оценка: I_hat_k = <I_k> * [sum w_m * Z_m] / [sum w_m].
    """
    img_c = np.maximum(img_current.astype(np.float64), 1e-8)
    mean_k = _spatial_boxcar(img_c, win=win)

    if temporal_stack is None or len(temporal_stack) <= 1:
        # При одной дате: фильтрация Ли на основе локальной дисперсии
        var_k = _spatial_boxcar(img_c ** 2, win=win) - (mean_k ** 2)
        var_k = np.maximum(var_k, 0.0)
        looks = 4.4
        weight = np.maximum(0.0, (var_k - (mean_k ** 2) / looks) / np.maximum(var_k, 1e-8))
        res = mean_k + weight * (img_c - mean_k)
        return np.maximum(res, 1e-8).astype(np.float32)

    M = len(temporal_stack)
    weights_sum = np.ones_like(img_c, dtype=np.float64)  # Текущая дата всегда имеет вес 1
    weighted_z_sum = (img_c / mean_k).copy()

    for m in range(M):
        im_m = np.maximum(temporal_stack[m].astype(np.float64), 1e-8)
        mean_m = _spatial_boxcar(im_m, win=win)
        ratio_db = np.abs(10.0 * np.log10(mean_k / mean_m))

        # Адаптивный вес: 1 если поверхность стабильна, плавный спад при изменениях
        is_stable = (ratio_db <= delta_thresh_db).astype(np.float64)
        z_m = im_m / mean_m

        weights_sum += is_stable
        weighted_z_sum += is_stable * z_m

    z_mean = weighted_z_sum / np.maximum(weights_sum, 1.0)
    filt = mean_k * z_mean
    return np.maximum(filt, 1e-8).astype(np.float32)


@register_filter(
    filter_id="tau_v",
    name="22. TAU-V Multitemporal Filter (Temporal Adaptive)",
    category="multitemp",
    default_kwargs={"delta_thresh_db": 2.0, "win": 7},
    description="Тест-адаптивный многовременной фильтр: проверяет гипотезу отсутствия структурных изменений между датами и нормирует локальные средние.",
    last_modified="2026-11-09"
)
def filter_tau_v(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    delta_thresh_db: float = 2.0,
    win: int = 7,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=win)
    out_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=win)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 3. ПРОСТРАНСТВЕННЫЙ АДАПТИВНЫЙ ФИЛЬТР ПОЛЬЦЕЛЯ-СПОКОЙНОГО (TAU-P)
# -----------------------------------------------------------------------------

def _apply_tau_p_1ch(
    img: np.ndarray,
    radius: int = 2,
    h_param: float = 1.8,
    looks: float = 4.4
) -> np.ndarray:
    """Вычисляет пространственный тест-адаптивный фильтр Польцеля-Спокойного (TAU-P):
    Веса окрестности вычисляются по симметризованному расстоянию Кульбака-Лейблера для гамма-распределения:
    d(u, v) = L * (u/v + v/u - 2)
    w(x, y) = exp( - d(u_bar, v_bar) / h^2 )
    где u_bar, v_bar - пилотные оценки локального среднего 3х3.
    """
    img_c = np.maximum(img.astype(np.float64), 1e-8)
    H, W = img_c.shape

    # Пилотная оценка локального среднего для стабильного расчета весов
    pilot = _spatial_boxcar(img_c, win=3)

    weight_sum = np.zeros_like(img_c, dtype=np.float64)
    val_sum = np.zeros_like(img_c, dtype=np.float64)

    h_sq = max(h_param ** 2, 0.1)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            # Пространственный сдвиг
            shifted_img = np.roll(np.roll(img_c, dy, axis=0), dx, axis=1)
            shifted_pilot = np.roll(np.roll(pilot, dy, axis=0), dx, axis=1)

            # Гамма-дивергенция отношения интенсивностей
            ratio = pilot / shifted_pilot
            inv_ratio = shifted_pilot / pilot
            d_kl = looks * (ratio + inv_ratio - 2.0)
            d_kl = np.maximum(d_kl, 0.0)

            # Вес по сходству текстуры и расстоянию в пикселях
            spatial_dist_sq = float(dx * dx + dy * dy)
            w = np.exp(-d_kl / h_sq) * np.exp(-spatial_dist_sq / float(2 * (radius + 1) ** 2))

            weight_sum += w
            val_sum += w * shifted_img

    filt = val_sum / np.maximum(weight_sum, 1e-10)
    return np.maximum(filt, 1e-8).astype(np.float32)


@register_filter(
    filter_id="tau_p",
    name="23. TAU-P Spatial Filter (Polzehl-Spokoiny Gamma)",
    category="spatial",
    default_kwargs={"radius": 2, "h_param": 1.8},
    description="Пространственный тест-адаптивный фильтр на основе гамма-дивергенции Польцеля-Спокойного с сохранением границ и точечных целей.",
    last_modified="2026-11-09"
)
def filter_tau_p(
    vv: np.ndarray,
    vh: np.ndarray,
    radius: int = 2,
    h_param: float = 1.8,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_tau_p_1ch(vv, radius=radius, h_param=h_param)
    out_vh = _apply_tau_p_1ch(vh, radius=radius, h_param=h_param)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 4. J-ИНВАРИАНТНЫЙ ФИЛЬТР ЛИ (J-INVARIANT CENTER-BLIND LEE)
# -----------------------------------------------------------------------------

def _apply_j_inv_lee_1ch(img: np.ndarray, win: int = 5, looks: float = 4.4) -> np.ndarray:
    """Вычисляет J-инвариантный фильтр Ли с исключением центрального пикселя:
    В классическом фильтре Ли центральный пиксель входит в расчет mu и var,
    из-за чего сильный шумовой выброс завышает var и вес W стремится к 1 (шум проходит без сглаживания).
    В J-инвариантном фильтре Ли ядро исключает центр (W_c = 0), что делает локальную оценку
    строго независимой от текущей реализации спекла в пикселе (J-invariance).
    """
    img_c = np.maximum(img.astype(np.float64), 1e-8)
    N = win * win - 1

    # Ядро без центрального элемента
    kernel = np.ones((win, win), dtype=np.float64)
    kernel[win // 2, win // 2] = 0.0
    kernel /= float(N)

    mean_blind = ndimage.convolve(img_c, kernel, mode="reflect")
    sq_blind = ndimage.convolve(img_c ** 2, kernel, mode="reflect")
    var_blind = np.maximum(sq_blind - (mean_blind ** 2), 0.0)

    # Вес Ли по незагрязненным центральным пикселем оценкам
    sigma_speckle_sq = (mean_blind ** 2) / looks
    weight = np.maximum(0.0, (var_blind - sigma_speckle_sq) / np.maximum(var_blind + 1e-10, 1e-8))
    weight = np.clip(weight, 0.0, 1.0)

    filt = mean_blind + weight * (img_c - mean_blind)
    return np.maximum(filt, 1e-8).astype(np.float32)


@register_filter(
    filter_id="j_inv_lee",
    name="24. J-Invariant Center-Blind Lee Filter",
    category="spatial",
    default_kwargs={"win": 5},
    description="J-инвариантный фильтр Ли: исключает центральный пиксель из оценки среднего и дисперсии, гарантируя несмещенность и подавляя импульсные всплески спекла.",
    last_modified="2026-11-09"
)
def filter_j_inv_lee(
    vv: np.ndarray,
    vh: np.ndarray,
    win: int = 5,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_j_inv_lee_1ch(vv, win=win)
    out_vh = _apply_j_inv_lee_1ch(vh, win=win)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 5. ДВУХСТАДИЙНЫЙ ГИБРИДНЫЙ КАСКАД TAU-V + TAU-P
# -----------------------------------------------------------------------------

@register_filter(
    filter_id="cascade_tau_v_p",
    name="25. Cascade: TAU-V (Temporal) + TAU-P (Spatial)",
    category="cascade",
    default_kwargs={"delta_thresh_db": 2.0, "radius": 2, "h_param": 1.6},
    description="Гибридный каскад: первичное тест-адаптивное накопление по времени (TAU-V), затем прецизионное адаптивное пространственное сглаживание (TAU-P).",
    last_modified="2026-11-09"
)
def filter_cascade_tau_v_p(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    delta_thresh_db: float = 2.0,
    radius: int = 2,
    h_param: float = 1.6,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    # 1. Многовременная фаза TAU-V
    mid_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=7)
    mid_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=7)

    # 2. Пространственная адаптивная фаза TAU-P
    out_vv = _apply_tau_p_1ch(mid_vv, radius=radius, h_param=h_param)
    out_vh = _apply_tau_p_1ch(mid_vh, radius=radius, h_param=h_param)
    return out_vv, out_vh
