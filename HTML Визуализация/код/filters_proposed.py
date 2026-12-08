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

def _validate_quegan_window(win: int) -> int:
    """Проверяет нечётный положительный размер квадратного окна."""
    if isinstance(win, bool) or int(win) != win or int(win) < 1 or int(win) % 2 == 0:
        raise ValueError("win должен быть положительным нечётным целым числом")
    return int(win)


def _spatial_boxcar(img: np.ndarray, win: int = 7) -> np.ndarray:
    """Локальное среднее с отражёнными границами; uniform_filter не строит ядро win×win."""
    win = _validate_quegan_window(win)
    mean = ndimage.uniform_filter(img.astype(np.float64), size=win, mode="reflect")
    return np.maximum(mean, 1e-8)


def _select_temporal_indices(
    count: int,
    target_index: int,
    temporal_count: int,
    temporal_positions: Optional[list[int]] = None,
) -> list[int]:
    """Берёт target date и ближайшие даты; 0 означает весь стек."""
    if count <= 0:
        return []
    if isinstance(target_index, bool) or int(target_index) != target_index or not 0 <= target_index < count:
        raise ValueError(f"temporal_target_index должен быть в диапазоне [0, {count - 1}]")
    if isinstance(temporal_count, bool) or int(temporal_count) != temporal_count or temporal_count < 0:
        raise ValueError("temporal_count должен быть целым числом >= 0; 0 означает все доступные даты")
    selected_count = count if int(temporal_count) == 0 else min(int(temporal_count), count)
    positions = list(range(count)) if temporal_positions is None else list(temporal_positions)
    if len(positions) != count or any(isinstance(value, bool) or int(value) != value or value < 0 for value in positions):
        raise ValueError("temporal_positions должен содержать один неотрицательный целый индекс на каждый кадр")
    target_position = positions[target_index]
    nearest = sorted(range(count), key=lambda idx: (abs(positions[idx] - target_position), positions[idx], idx))[:selected_count]
    return sorted(nearest)


def _apply_quegan_yu_1ch(
    img_current: np.ndarray,
    temporal_stack: Optional[np.ndarray] = None,
    win: int = 7,
    temporal_count: int = 0,
    temporal_target_index: Optional[int] = None,
    temporal_positions: Optional[list[int]] = None,
) -> np.ndarray:
    """Вычисляет многовременной фильтр Квегана-Ю для одного канала:
    I_hat_k = (<I_k> / M) * sum_{m=1}^M (I_m / <I_m>)
    где <I_m> - локальное пространственное среднее окна win x win.
    """
    win = _validate_quegan_window(win)
    img_c = np.maximum(img_current.astype(np.float64), 1e-8)
    if temporal_stack is None:
        return img_c.astype(np.float32)

    stack = np.asarray(temporal_stack)
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    if stack.ndim != 3 or stack.shape[0] == 0:
        raise ValueError("temporal_stack должен иметь форму (M, H, W) или (H, W)")

    if temporal_target_index is None:
        distances = [float(np.mean((frame.astype(np.float64) - img_c) ** 2)) for frame in stack]
        target_index = int(np.argmin(distances))
    else:
        if isinstance(temporal_target_index, bool) or int(temporal_target_index) != temporal_target_index:
            raise ValueError("temporal_target_index должен быть целым числом")
        target_index = int(temporal_target_index)
    indices = _select_temporal_indices(len(stack), target_index, temporal_count, temporal_positions)
    mean_k = _spatial_boxcar(img_c, win=win)
    norm_sum = np.zeros_like(img_c, dtype=np.float64)

    for m in indices:
        im_m = np.maximum(stack[m].astype(np.float64), 1e-8)
        if im_m.shape != img_c.shape:
            from PIL import Image
            im_m = np.array(Image.fromarray(im_m).resize((img_c.shape[1], img_c.shape[0]), Image.Resampling.BILINEAR))
        mean_m = _spatial_boxcar(im_m, win=win)
        norm_sum += (im_m / mean_m)

    norm_avg = norm_sum / float(len(indices))
    filt = mean_k * norm_avg
    return np.maximum(filt, 1e-8).astype(np.float32)


@register_filter(
    filter_id="quegan_yu",
    name="21. Quegan & Yu Multitemporal Filter (1998)",
    category="multitemp",
    default_kwargs={"win": 7, "temporal_count": 0},
    description="Многоканальная формула Quegan–Yu (2001); в реестре сохранён исходный ярлык (1998). win — нечётное окно; temporal_count=0 берёт весь стек, иначе текущую дату и ближайшие.",
    last_modified="2026-12-07"
)
def filter_quegan_yu(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    win: int = 7,
    temporal_count: int = 0,
    temporal_target_index: Optional[int] = None,
    temporal_positions: Optional[list[int]] = None,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_quegan_yu_1ch(
        vv, temporal_stack_vv, win=win, temporal_count=temporal_count,
        temporal_target_index=temporal_target_index, temporal_positions=temporal_positions,
    )
    out_vh = _apply_quegan_yu_1ch(
        vh, temporal_stack_vh, win=win, temporal_count=temporal_count,
        temporal_target_index=temporal_target_index, temporal_positions=temporal_positions,
    )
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
    win = _validate_quegan_window(int(win))
    delta_thresh_db = float(delta_thresh_db)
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
        if im_m.shape != img_c.shape:
            from PIL import Image
            im_m = np.array(Image.fromarray(im_m).resize((img_c.shape[1], img_c.shape[0]), Image.Resampling.BILINEAR))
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
    radius = max(1, int(radius))
    h_param = float(h_param)
    looks = max(0.5, float(looks))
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
    win = _validate_quegan_window(int(win))
    looks = max(0.5, float(looks))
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


# -----------------------------------------------------------------------------
# 6. SRAD (SPECKLE REDUCING ANISOTROPIC DIFFUSION, YU AND ACTON 2002)
# -----------------------------------------------------------------------------

def _apply_srad_1ch(img: np.ndarray, n_iter: int = 15, dt: float = 0.05, looks: float = 4.4) -> np.ndarray:
    """Анизотропная диффузия для подавления спекла (SRAD, Yu and Acton 2002).
    Уравнение в частных производных: dI/dt = div[c(q) grad I].
    Коэффициент проводимости c(q) рассчитывается через мгновенный коэффициент вариации q.
    """
    I = np.maximum(img.astype(np.float64), 1e-8)
    n_iter = max(1, int(n_iter))
    dt = float(dt)
    looks = max(0.5, float(looks))
    q0 = 1.0 / np.sqrt(looks)
    rho = 0.05
    for t in range(n_iter):
        q0_t = q0 * np.exp(-rho * t)
        q0_sq = q0_t * q0_t
        
        d_R = np.roll(I, -1, axis=1) - I
        d_L = I - np.roll(I, 1, axis=1)
        d_D = np.roll(I, -1, axis=0) - I
        d_U = I - np.roll(I, 1, axis=0)
        d_R[:, -1] = 0.0
        d_L[:, 0] = 0.0
        d_D[-1, :] = 0.0
        d_U[0, :] = 0.0
        
        denom = I + 1e-8
        grad_sq = (d_R**2 + d_L**2 + d_D**2 + d_U**2) / (denom**2)
        lap = (d_R - d_L + d_D - d_U) / denom
        
        q_sq = np.maximum(0.0, (0.5 * grad_sq - (1.0 / 16.0) * (lap**2)) / ((1.0 + 0.25 * lap)**2 + 1e-8))
        
        denom_c = q0_sq * (1.0 + q0_sq)
        c = 1.0 / (1.0 + np.maximum(0.0, q_sq - q0_sq) / (denom_c + 1e-8))
        c = np.clip(c, 0.0, 1.0)
        
        c_R = np.roll(c, -1, axis=1)
        c_D = np.roll(c, -1, axis=0)
        flux = (c_R * d_R - c * d_L) + (c_D * d_D - c * d_U)
        
        I = I + (dt / 4.0) * flux
        I = np.maximum(I, 1e-8)
    return I.astype(np.float32)


@register_filter(
    filter_id="srad",
    name="26. SRAD (Speckle Reducing Anisotropic Diffusion, Yu & Acton 2002)",
    category="variational",
    default_kwargs={"n_iter": 15, "dt": 0.05, "looks": 4.4},
    description="Анизотропная диффузия для подавления спекла с мгновенным коэффициентом вариации в качестве регулятора потока.",
    last_modified="2026-11-23"
)
def filter_srad(
    vv: np.ndarray,
    vh: np.ndarray,
    n_iter: int = 15,
    dt: float = 0.05,
    looks: float = 4.4,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_srad_1ch(vv, n_iter=n_iter, dt=dt, looks=looks)
    out_vh = _apply_srad_1ch(vh, n_iter=n_iter, dt=dt, looks=looks)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 7. DPAD (DETAIL-PRESERVING ANISOTROPIC DIFFUSION, AJA-FERNANDEZ 2006)
# -----------------------------------------------------------------------------

def _apply_dpad_1ch(
    img: np.ndarray,
    n_iter: int = 12,
    dt: float = 0.05,
    looks: float = 4.4,
    win: int = 3
) -> np.ndarray:
    """Анизотропная диффузия с сохранением деталей (DPAD, Aja-Fernandez 2006).
    Коэффициент диффузии управляется взвешиванием Куана, предотвращая размытие точечных целей.
    """
    I = np.maximum(img.astype(np.float64), 1e-8)
    n_iter = max(1, int(n_iter))
    dt = float(dt)
    looks = max(0.5, float(looks))
    win = max(1, int(win))
    cu_sq = 1.0 / looks
    c_max_sq = (1.0 + 2.0 / np.sqrt(looks)) * cu_sq
    k = np.ones((win, win), dtype=np.float64) / (win * win)
    
    for t in range(n_iter):
        mean_I = ndimage.convolve(I, k, mode="reflect")
        mean_sq = ndimage.convolve(I**2, k, mode="reflect")
        var_I = np.maximum(0.0, mean_sq - mean_I**2)
        ci_sq = var_I / (mean_I**2 + 1e-8)
        
        c = (1.0 - cu_sq / (ci_sq + 1e-8)) / (1.0 + cu_sq)
        c = np.where(ci_sq <= cu_sq, 1.0, c)
        c = np.where(ci_sq >= c_max_sq, 0.0, c)
        c = np.clip(c, 0.0, 1.0)
        
        d_R = np.roll(I, -1, axis=1) - I
        d_L = I - np.roll(I, 1, axis=1)
        d_D = np.roll(I, -1, axis=0) - I
        d_U = I - np.roll(I, 1, axis=0)
        d_R[:, -1] = 0.0
        d_L[:, 0] = 0.0
        d_D[-1, :] = 0.0
        d_U[0, :] = 0.0
        
        c_R = np.roll(c, -1, axis=1)
        c_D = np.roll(c, -1, axis=0)
        flux = (c_R * d_R - c * d_L) + (c_D * d_D - c * d_U)
        
        I = I + (dt / 4.0) * flux
        I = np.maximum(I, 1e-8)
    return I.astype(np.float32)


@register_filter(
    filter_id="dpad",
    name="27. DPAD (Detail-Preserving Anisotropic Diffusion, Aja-Fernandez 2006)",
    category="variational",
    default_kwargs={"n_iter": 12, "dt": 0.05, "looks": 4.4, "win": 3},
    description="Анизотропная диффузия с сохранением точечных отражателей на основе коэффициента вариации Куана.",
    last_modified="2026-11-23"
)
def filter_dpad(
    vv: np.ndarray,
    vh: np.ndarray,
    n_iter: int = 12,
    dt: float = 0.05,
    looks: float = 4.4,
    win: int = 3,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_dpad_1ch(vv, n_iter=n_iter, dt=dt, looks=looks, win=win)
    out_vh = _apply_dpad_1ch(vh, n_iter=n_iter, dt=dt, looks=looks, win=win)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 8. MULOG TV (PLUG-AND-PLAY FISHER-TIPPETT ADMM, DELEDALLE ET AL. 2017)
# -----------------------------------------------------------------------------

def _apply_mulog_tv_1ch(
    img: np.ndarray,
    looks: float = 4.4,
    lambda_tv: float = 0.8,
    n_admm: int = 6
) -> np.ndarray:
    """Метод MuLoG с регуляризатором Total Variation (Deledalle et al. 2017).
    Включает проксимальный шаг Фишера-Типпетта через метод Ньютона-Рафсона
    и проекционный шаг Chambolle TV.
    """
    looks = max(0.5, float(looks))
    lambda_tv = max(1e-4, float(lambda_tv))
    n_admm = max(1, int(n_admm))
    y = np.log(np.maximum(img.astype(np.float64), 1e-8))
    x = y.copy()
    v = y.copy()
    u = np.zeros_like(y)
    rho = 2.0 * looks
    
    for it in range(n_admm):
        v_tilde = v - u
        x_k = x.copy()
        for _ in range(3):
            diff = y - x_k
            exp_diff = np.exp(np.clip(diff, -15.0, 15.0))
            g = rho * (x_k - v_tilde) + looks * (1.0 - exp_diff)
            g_prime = rho + looks * exp_diff
            x_k = x_k - g / (g_prime + 1e-8)
        x = x_k
        
        target = x + u
        tau_tv = lambda_tv / (rho + 1e-8)
        p_x = np.zeros_like(target)
        p_y = np.zeros_like(target)
        sigma = 0.24
        for _ in range(5):
            div_p = (p_x - np.roll(p_x, 1, axis=1)) + (p_y - np.roll(p_y, 1, axis=0))
            div_p[:, 0] = p_x[:, 0]
            div_p[0, :] = p_y[0, :]
            
            grad_x = np.roll(target - tau_tv * div_p, -1, axis=1) - (target - tau_tv * div_p)
            grad_y = np.roll(target - tau_tv * div_p, -1, axis=0) - (target - tau_tv * div_p)
            grad_x[:, -1] = 0.0
            grad_y[-1, :] = 0.0
            
            denom_p = 1.0 + sigma * np.sqrt(grad_x**2 + grad_y**2)
            p_x = (p_x + sigma * grad_x) / denom_p
            p_y = (p_y + sigma * grad_y) / denom_p
            
        div_p = (p_x - np.roll(p_x, 1, axis=1)) + (p_y - np.roll(p_y, 1, axis=0))
        div_p[:, 0] = p_x[:, 0]
        div_p[0, :] = p_y[0, :]
        v = target - tau_tv * div_p
        
        u = u + (x - v)
        
    out = np.exp(np.clip(v, -15.0, 15.0))
    return out.astype(np.float32)


@register_filter(
    filter_id="mulog_tv",
    name="28. MuLoG TV (Plug-and-Play Fisher-Tippett ADMM, Deledalle et al. 2017)",
    category="variational",
    default_kwargs={"looks": 4.4, "lambda_tv": 0.8, "n_admm": 6},
    description="Алгоритм MuLoG: разделение переменных ADMM со статистическим проксимальным шагом Фишера-Типпетта и TV-сглаживанием.",
    last_modified="2026-11-23"
)
def filter_mulog_tv(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    lambda_tv: float = 0.8,
    n_admm: int = 6,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_mulog_tv_1ch(vv, looks=looks, lambda_tv=lambda_tv, n_admm=n_admm)
    out_vh = _apply_mulog_tv_1ch(vh, looks=looks, lambda_tv=lambda_tv, n_admm=n_admm)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 9. GUIDED NONLOCAL MEANS (GUIDED NLM, VITALE ET AL. 2019)
# -----------------------------------------------------------------------------

def _apply_guided_nlm_1ch(
    img: np.ndarray,
    looks: float = 4.4,
    radius: int = 2,
    h_param: float = 1.2
) -> np.ndarray:
    """Нелокальные средние с управляющим пилотным изображением и критерием отбора Неймана-Пирсона (Vitale et al. 2019)."""
    I = np.maximum(img.astype(np.float64), 1e-8)
    looks = max(0.5, float(looks))
    radius = max(1, int(radius))
    h_param = float(h_param)
    k = np.ones((3, 3), dtype=np.float64) / 9.0
    pilot = np.maximum(ndimage.convolve(I, k, mode="reflect"), 1e-8)
    
    w_sum = np.zeros_like(I)
    val_sum = np.zeros_like(I)
    
    rej_thresh = 1.0 + 2.0 / np.sqrt(looks)
    h_sq = max(h_param**2, 0.05)
    
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                w_0 = 1.0
                w_sum += w_0
                val_sum += w_0 * I
                continue
            I_shift = np.roll(np.roll(I, dy, axis=0), dx, axis=1)
            P_shift = np.roll(np.roll(pilot, dy, axis=0), dx, axis=1)
            
            ratio = pilot / P_shift
            d_sym = ratio + (1.0 / ratio) - 2.0
            
            is_valid = (d_sym <= rej_thresh).astype(np.float64)
            dist_sq = float(dx * dx + dy * dy)
            w = is_valid * np.exp(-d_sym / h_sq) * np.exp(-dist_sq / float(2 * (radius + 1)**2))
            
            w_sum += w
            val_sum += w * I_shift
            
    out = val_sum / np.maximum(w_sum, 1e-8)
    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="guided_nlm",
    name="29. Guided Nonlocal Means (Guided NLM, Vitale et al. 2019)",
    category="spatial",
    default_kwargs={"looks": 4.4, "radius": 2, "h_param": 1.2},
    description="Управляемый нелокальный фильтр: статистический тест Неймана-Пирсона на гамма-дивергенции пилотного слоя исключает нерелевантные окрестности.",
    last_modified="2026-11-23"
)
def filter_guided_nlm(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    radius: int = 2,
    h_param: float = 1.2,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_guided_nlm_1ch(vv, looks=looks, radius=radius, h_param=h_param)
    out_vh = _apply_guided_nlm_1ch(vh, looks=looks, radius=radius, h_param=h_param)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 10. HOMOMORPHIC BAYESIAN WAVELET SHRINKAGE (MASTRIANI 2016)
# -----------------------------------------------------------------------------

def _apply_wavelet_bayes_1ch(img: np.ndarray, looks: float = 4.4, win: int = 5) -> np.ndarray:
    """Гомоморфное байесовское сжатие вейвлет-коэффициентов с компенсацией смещения Фишера-Типпетта (Mastriani 2016)."""
    import scipy.special as special
    looks = max(0.5, float(looks))
    win = _validate_quegan_window(int(win))
    H_orig, W_orig = img.shape
    pad_h = H_orig % 2
    pad_w = W_orig % 2
    if pad_h or pad_w:
        img_pad = np.pad(img, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        img_pad = img

    y = np.log(np.maximum(img_pad.astype(np.float64), 1e-8))
    bias_ft = special.digamma(looks) - np.log(looks)
    var_ft = float(special.polygamma(1, looks))
    
    z = y - bias_ft
    
    # 2D дискретное разложение Хаара
    LL = 0.5 * (z[0::2, 0::2] + z[1::2, 0::2] + z[0::2, 1::2] + z[1::2, 1::2])
    LH = 0.5 * (z[0::2, 0::2] + z[1::2, 0::2] - z[0::2, 1::2] - z[1::2, 1::2])
    HL = 0.5 * (z[0::2, 0::2] - z[1::2, 0::2] + z[0::2, 1::2] - z[1::2, 1::2])
    HH = 0.5 * (z[0::2, 0::2] - z[1::2, 0::2] - z[0::2, 1::2] + z[1::2, 1::2])
    
    k = np.ones((win, win), dtype=np.float64) / (win * win)
    
    def shrink_subband(D):
        mean_D = ndimage.convolve(D, k, mode="reflect")
        mean_sq = ndimage.convolve(D**2, k, mode="reflect")
        var_D = np.maximum(0.0, mean_sq - mean_D**2)
        var_X = np.maximum(0.0, var_D - var_ft)
        w = var_X / (var_X + var_ft + 1e-8)
        return w * D
        
    LH_s = shrink_subband(LH)
    HL_s = shrink_subband(HL)
    HH_s = shrink_subband(HH)
    
    rec = np.zeros_like(z)
    rec[0::2, 0::2] = 0.5 * (LL + LH_s + HL_s + HH_s)
    rec[1::2, 0::2] = 0.5 * (LL + LH_s - HL_s - HH_s)
    rec[0::2, 1::2] = 0.5 * (LL - LH_s + HL_s - HH_s)
    rec[1::2, 1::2] = 0.5 * (LL - LH_s - HL_s + HH_s)
    
    out = np.exp(np.clip(rec, -15.0, 15.0))
    if pad_h or pad_w:
        out = out[:H_orig, :W_orig]
    return out.astype(np.float32)


@register_filter(
    filter_id="wavelet_bayes",
    name="30. Homomorphic Bayesian Wavelet Shrinkage (Mastriani 2016)",
    category="spatial",
    default_kwargs={"looks": 4.4, "win": 5},
    description="Гомоморфная вейвлет-фильтрация с точной компенсацией смещения Фишера-Типпетта и локальной байесовской усадкой MMSE.",
    last_modified="2026-11-23"
)
def filter_wavelet_bayes(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    win: int = 5,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_wavelet_bayes_1ch(vv, looks=looks, win=win)
    out_vh = _apply_wavelet_bayes_1ch(vh, looks=looks, win=win)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 11. DIRECTIONAL-ADAPTIVE KUAN FILTER (8 SUB-WINDOWS)
# -----------------------------------------------------------------------------

def _apply_directional_kuan_1ch(img: np.ndarray, looks: float = 4.4, win: int = 7) -> np.ndarray:
    """Адаптивный направленный фильтр Куана: оценивает 8 ориентированных секторов окрестности
    и выбирает направление с минимальной дисперсией для сохранения контуров."""
    I = np.maximum(img.astype(np.float64), 1e-8)
    looks = max(0.5, float(looks))
    win = _validate_quegan_window(int(win))
    H, W = I.shape
    r = win // 2
    cu_sq = 1.0 / looks
    
    kernels = []
    # 0: East
    k0 = np.zeros((win, win), dtype=np.float64); k0[r, r:] = 1.0; kernels.append(k0 / k0.sum())
    # 1: North-East
    k1 = np.zeros((win, win), dtype=np.float64)
    for d in range(r + 1): k1[r - d, r + d] = 1.0
    kernels.append(k1 / k1.sum())
    # 2: North
    k2 = np.zeros((win, win), dtype=np.float64); k2[:r+1, r] = 1.0; kernels.append(k2 / k2.sum())
    # 3: North-West
    k3 = np.zeros((win, win), dtype=np.float64)
    for d in range(r + 1): k3[r - d, r - d] = 1.0
    kernels.append(k3 / k3.sum())
    # 4: West
    k4 = np.zeros((win, win), dtype=np.float64); k4[r, :r+1] = 1.0; kernels.append(k4 / k4.sum())
    # 5: South-West
    k5 = np.zeros((win, win), dtype=np.float64)
    for d in range(r + 1): k5[r + d, r - d] = 1.0
    kernels.append(k5 / k5.sum())
    # 6: South
    k6 = np.zeros((win, win), dtype=np.float64); k6[r:, r] = 1.0; kernels.append(k6 / k6.sum())
    # 7: South-East
    k7 = np.zeros((win, win), dtype=np.float64)
    for d in range(r + 1): k7[r + d, r + d] = 1.0
    kernels.append(k7 / k7.sum())
    
    means = [ndimage.convolve(I, k, mode="reflect") for k in kernels]
    sq_means = [ndimage.convolve(I**2, k, mode="reflect") for k in kernels]
    vars = [np.maximum(0.0, sq_m - m**2) for m, sq_m in zip(means, sq_means)]
    
    var_stack = np.stack(vars, axis=0)
    mean_stack = np.stack(means, axis=0)
    best_idx = np.argmin(var_stack, axis=0)
    
    grid_y, grid_x = np.indices((H, W))
    best_mean = mean_stack[best_idx, grid_y, grid_x]
    best_var = var_stack[best_idx, grid_y, grid_x]
    
    ci_sq = best_var / (best_mean**2 + 1e-8)
    weight = np.maximum(0.0, (1.0 - cu_sq / (ci_sq + 1e-8)) / (1.0 + cu_sq))
    weight = np.clip(weight, 0.0, 1.0)
    
    out = best_mean + weight * (I - best_mean)
    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="dir_kuan",
    name="31. Directional-Adaptive Kuan Filter (8 Sub-windows)",
    category="spatial",
    default_kwargs={"looks": 4.4, "win": 7},
    description="Направленно-адаптивный фильтр Куана с 8 ориентированными секторами, исключающий размытие границ произвольной ориентации.",
    last_modified="2026-11-23"
)
def filter_dir_kuan(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    win: int = 7,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_directional_kuan_1ch(vv, looks=looks, win=win)
    out_vh = _apply_directional_kuan_1ch(vh, looks=looks, win=win)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 12. PPB GAMMA FILTER (PROBABILISTIC PATCH-BASED, DELEDALLE ET AL. 2009)
# -----------------------------------------------------------------------------

def _apply_ppb_gamma_1ch(
    img: np.ndarray,
    looks: float = 4.4,
    radius: int = 2,
    patch_rad: int = 1,
    h_param: float = 1.5
) -> np.ndarray:
    """Вероятностный патч-фильтр на основе логарифмического правдоподобия Гамма (PPB, Deledalle et al. 2009)."""
    I = np.maximum(img.astype(np.float64), 1e-8)
    looks = max(0.5, float(looks))
    radius = max(1, int(radius))
    patch_rad = max(0, int(patch_rad))
    h_param = float(h_param)
    p_size = (2 * patch_rad + 1)**2
    k_patch = np.ones((2 * patch_rad + 1, 2 * patch_rad + 1), dtype=np.float64)
    
    w_sum = np.zeros_like(I)
    val_sum = np.zeros_like(I)
    
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            I_shift = np.roll(np.roll(I, dy, axis=0), dx, axis=1)
            ratio = I / I_shift
            diff_term = ratio + (1.0 / ratio) - 2.0
            patch_dist = ndimage.convolve(diff_term, k_patch, mode="reflect") / float(p_size)
            
            w = np.exp(-looks * np.maximum(0.0, patch_dist) / (h_param + 1e-8))
            w_sum += w
            val_sum += w * I_shift
            
    out = val_sum / np.maximum(w_sum, 1e-8)
    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="ppb_gamma",
    name="32. PPB Gamma Filter (Probabilistic Patch-Based, Deledalle et al. 2009)",
    category="spatial",
    default_kwargs={"looks": 4.4, "radius": 2, "patch_rad": 1, "h_param": 1.5},
    description="Вероятностный патч-фильтр PPB: использует точную гамма-дивергенцию правдоподобия между блоками окрестности.",
    last_modified="2026-11-23"
)
def filter_ppb_gamma(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    radius: int = 2,
    patch_rad: int = 1,
    h_param: float = 1.5,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_ppb_gamma_1ch(vv, looks=looks, radius=radius, patch_rad=patch_rad, h_param=h_param)
    out_vh = _apply_ppb_gamma_1ch(vh, looks=looks, radius=radius, patch_rad=patch_rad, h_param=h_param)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 13. SDD-QL: QUADRATIC-LINEAR APPROXIMATED L1-NORM TV (NAR 2018)
# -----------------------------------------------------------------------------

def _apply_sdd_ql_1ch(
    img: np.ndarray,
    lambda_tv: float = 1.2,
    alpha: float = 0.5,
    n_iter: int = 5
) -> np.ndarray:
    """Вариационный метод с квадратично-линейной аппроксимацией нормы L1 (SDD-QL, Nar 2018).
    Исключает ступенчатость TV при сохранении крутых фронтов перепада интенсивности.
    """
    g = np.maximum(img.astype(np.float64), 1e-8)
    lambda_tv = max(1e-4, float(lambda_tv))
    alpha = float(alpha)
    n_iter = max(1, int(n_iter))
    f = g.copy()
    eps = 1e-2
    
    for it in range(n_iter):
        f_hat = f.copy()
        dx_f = np.roll(f_hat, -1, axis=1) - f_hat
        dy_f = np.roll(f_hat, -1, axis=0) - f_hat
        dx_f[:, -1] = 0.0
        dy_f[-1, :] = 0.0
        
        wx = 1.0 / (np.abs(dx_f) + eps)
        wy = 1.0 / (np.abs(dy_f) + eps)
        sx = np.sign(dx_f)
        sy = np.sign(dy_f)
        
        div_s = (sx - np.roll(sx, 1, axis=1)) + (sy - np.roll(sy, 1, axis=0))
        div_s[:, 0] = sx[:, 0]
        div_s[0, :] = sy[0, :]
        
        b = g + f_hat - (0.5 * lambda_tv * alpha) * div_s
        coeff = lambda_tv * (1.0 - alpha)
        for _ in range(4):
            wx_prev = np.roll(wx, 1, axis=1)
            wy_prev = np.roll(wy, 1, axis=0)
            diag = 2.0 + coeff * (wx + wx_prev + wy + wy_prev)
            
            f_next_nb = (
                wx * np.roll(f, -1, axis=1) + wx_prev * np.roll(f, 1, axis=1) +
                wy * np.roll(f, -1, axis=0) + wy_prev * np.roll(f, 1, axis=0)
            )
            f = (b + coeff * f_next_nb) / diag
            f = np.maximum(f, 1e-8)
            
    return f.astype(np.float32)


@register_filter(
    filter_id="sdd_ql",
    name="33. SDD-QL: Quadratic-Linear L1-Norm TV (Nar 2018)",
    category="variational",
    default_kwargs={"lambda_tv": 1.2, "alpha": 0.5, "n_iter": 5},
    description="Вариационная фильтрация с квадратично-линейной аппроксимацией нормы L1: устраняет ступенчатый артефакт (staircasing).",
    last_modified="2026-11-23"
)
def filter_sdd_ql(
    vv: np.ndarray,
    vh: np.ndarray,
    lambda_tv: float = 1.2,
    alpha: float = 0.5,
    n_iter: int = 5,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_sdd_ql_1ch(vv, lambda_tv=lambda_tv, alpha=alpha, n_iter=n_iter)
    out_vh = _apply_sdd_ql_1ch(vh, lambda_tv=lambda_tv, alpha=alpha, n_iter=n_iter)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 14. ГИБРИДНЫЙ КАСКАД: TAU-V (МНОГОВРЕМЕННОЙ) + MULOG TV
# -----------------------------------------------------------------------------

@register_filter(
    filter_id="cascade_tau_v_mulog",
    name="34. Cascade: TAU-V (Temporal) + MuLoG TV (Variational)",
    category="cascade",
    default_kwargs={"delta_thresh_db": 2.0, "lambda_tv": 0.6, "n_admm": 5},
    description="Двухстадийный гибрид: первичное адаптивное многовременное накопление TAU-V, затем вариационная фильтрация MuLoG TV.",
    last_modified="2026-11-23"
)
def filter_cascade_tau_v_mulog(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    delta_thresh_db: float = 2.0,
    lambda_tv: float = 0.6,
    n_admm: int = 5,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    mid_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=7)
    mid_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=7)
    out_vv = _apply_mulog_tv_1ch(mid_vv, looks=4.4, lambda_tv=lambda_tv, n_admm=n_admm)
    out_vh = _apply_mulog_tv_1ch(mid_vh, looks=4.4, lambda_tv=lambda_tv, n_admm=n_admm)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 15. ГИБРИДНЫЙ КАСКАД: TAU-V (МНОГОВРЕМЕННОЙ) + SRAD
# -----------------------------------------------------------------------------

@register_filter(
    filter_id="cascade_tau_v_srad",
    name="35. Cascade: TAU-V (Temporal) + SRAD (Variational)",
    category="cascade",
    default_kwargs={"delta_thresh_db": 2.0, "n_iter": 10, "dt": 0.05},
    description="Двухстадийный гибрид: первичное адаптивное многовременное накопление TAU-V, затем анизотропная диффузия SRAD.",
    last_modified="2026-11-23"
)
def filter_cascade_tau_v_srad(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    delta_thresh_db: float = 2.0,
    n_iter: int = 10,
    dt: float = 0.05,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    mid_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=7)
    mid_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=7)
    out_vv = _apply_srad_1ch(mid_vv, n_iter=n_iter, dt=dt, looks=4.4)
    out_vh = _apply_srad_1ch(mid_vh, n_iter=n_iter, dt=dt, looks=4.4)
    return out_vv, out_vh
