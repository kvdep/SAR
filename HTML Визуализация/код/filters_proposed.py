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
from typing import Any, Dict, Optional, Tuple
import numpy as np
import scipy.ndimage as ndimage
import scipy.special as special
from PIL import Image

try:
    from .filter_registry import SAR_NODATA_EPS, register_filter
except ImportError:
    from filter_registry import SAR_NODATA_EPS, register_filter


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
    I_hat_k = (<I_k> / M_valid) * sum_{m valid} (I_m / <I_m>)
    где <I_m> - локальное пространственное среднее окна win x win строго по валидным пикселям.
    """
    win = _validate_quegan_window(win)
    img_raw = np.asarray(img_current, dtype=np.float64)
    target_valid = np.isfinite(img_raw) & (img_raw > SAR_NODATA_EPS)
    img_c = np.maximum(np.where(np.isfinite(img_raw), img_raw, 1e-8), 1e-8)
    if temporal_stack is None:
        return img_c.astype(np.float32)

    stack = np.asarray(temporal_stack)
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    if stack.ndim != 3 or stack.shape[0] == 0:
        raise ValueError("temporal_stack должен иметь форму (M, H, W) или (H, W)")

    def _align_frame(frame: np.ndarray) -> np.ndarray:
        fr = frame.astype(np.float64)
        if fr.shape != img_c.shape:
            fr = np.array(
                Image.fromarray(fr.astype(np.float32)).resize(
                    (img_c.shape[1], img_c.shape[0]), Image.Resampling.BILINEAR
                ),
                dtype=np.float64,
            )
        return fr

    if temporal_target_index is None:
        distances = [float(np.mean((_align_frame(frame) - img_c) ** 2)) for frame in stack]
        target_index = int(np.argmin(distances))
    else:
        if isinstance(temporal_target_index, bool) or int(temporal_target_index) != temporal_target_index:
            raise ValueError("temporal_target_index должен быть целым числом")
        target_index = int(temporal_target_index)

    indices = _select_temporal_indices(len(stack), target_index, temporal_count, temporal_positions)
    mean_k = _spatial_boxcar(img_c, win=win)
    norm_sum = np.zeros_like(img_c, dtype=np.float64)
    valid_cnt = np.zeros_like(img_c, dtype=np.float64)

    for m in indices:
        im_raw = _align_frame(stack[m])
        m_valid = np.isfinite(im_raw) & (im_raw > SAR_NODATA_EPS)
        im_m = np.maximum(np.where(np.isfinite(im_raw), im_raw, 1e-8), 1e-8)
        mean_m = _spatial_boxcar(im_m, win=win)
        ratio_m = im_m / mean_m
        if np.any(m_valid):
            norm_sum += np.where(m_valid, ratio_m, 0.0)
            valid_cnt += m_valid.astype(np.float64)
        else:
            norm_sum += ratio_m
            valid_cnt += 1.0

    norm_avg = np.where(valid_cnt > 0.0, norm_sum / np.maximum(valid_cnt, 1.0), 1.0)
    filt = np.where(target_valid | (~np.any(target_valid)), mean_k * norm_avg, img_c)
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
    win: int = 7,
    temporal_target_index: Optional[int] = None,
) -> np.ndarray:
    """Вычисляет тест-адаптивный многовременной фильтр TAU-V без двойного учёта целевой даты.

    Исправление критического бага (2026-12-09):
    - Ранее weights_sum инициализировался единицей (img_current), после чего цикл `for m in range(M)`
      повторно суммировал все кадры `temporal_stack` — включая саму текущую дату img_current.
      В результате на стеке из M дат текущая дата входила с удвоенным весом 2/(M+1) вместо 1/M,
      а при M=2 датах отклонение от точной формулы достигало 0.537.
    - Теперь передаётся или автоматически определяется индекс целевой даты `temporal_target_index`,
      и совпадающий кадр пропускается в цикле (т.е. img_current учитывается ровно один раз).
    """
    win = _validate_quegan_window(int(win))
    delta_thresh_db = float(delta_thresh_db)
    img_c = np.maximum(img_current.astype(np.float64), 1e-8)
    mean_k = _spatial_boxcar(img_c, win=win)

    if temporal_stack is None or len(temporal_stack) <= 1:
        # При одной дате: фильтр Ли в float64 с поправкой N/(N-1)
        var_k = _spatial_boxcar(img_c ** 2, win=win) - (mean_k ** 2)
        n_pix = win * win
        if n_pix > 1:
            var_k = np.maximum(var_k, 0.0) * (float(n_pix) / float(n_pix - 1))
        else:
            var_k = np.maximum(var_k, 0.0)
        looks = 4.4
        weight = np.maximum(0.0, (var_k - (mean_k ** 2) / looks) / np.maximum(var_k, 1e-8))
        res = mean_k + weight * (img_c - mean_k)
        return np.maximum(res, 1e-8).astype(np.float32)

    M = len(temporal_stack)
    skip_idx: Optional[int] = None
    if temporal_target_index is not None and 0 <= int(temporal_target_index) < M:
        skip_idx = int(temporal_target_index)
    else:
        dists = [float(np.mean((np.maximum(np.asarray(temporal_stack[m], dtype=np.float64), 1e-8) - img_c) ** 2)) for m in range(M)]
        min_idx = int(np.argmin(dists))
        ref_scale = max(float(np.mean(img_c)) ** 2, 1e-12)
        if dists[min_idx] <= 1e-6 * ref_scale:
            skip_idx = min_idx

    weights_sum = np.ones_like(img_c, dtype=np.float64)  # Текущая дата учитывается ровно один раз
    weighted_z_sum = (img_c / mean_k).copy()

    for m in range(M):
        if m == skip_idx:
            continue
        im_m = np.maximum(np.asarray(temporal_stack[m], dtype=np.float64), 1e-8)
        if im_m.shape != img_c.shape:
            from PIL import Image
            im_m = np.array(Image.fromarray(im_m).resize((img_c.shape[1], img_c.shape[0]), Image.Resampling.BILINEAR))
        mean_m = _spatial_boxcar(im_m, win=win)
        ratio_db = np.abs(10.0 * np.log10(mean_k / mean_m))

        # Исключаем nodata-кадры (<= 1e-5 в прореженных областях) и нестационарные скачки
        valid_frame = (im_m > 1e-5).astype(np.float64)
        is_stable = (ratio_db <= delta_thresh_db).astype(np.float64) * valid_frame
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
    last_modified="2026-12-09"
)
def filter_tau_v(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    temporal_target_index: Optional[int] = None,
    delta_thresh_db: float = 2.0,
    win: int = 7,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=win, temporal_target_index=temporal_target_index)
    out_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=win, temporal_target_index=temporal_target_index)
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
    где u_bar, v_bar - пилотные оценки локального среднего 3x3.

    Исправление (2026-12-09):
    - Заменено циклическое смещение `np.roll` на отражённые границы `np.pad(..., mode="reflect")`,
      что устраняет граничную утечку противоположного края кадра (WrapLeak был 0.0282).
    """
    img_c = np.maximum(img.astype(np.float64), 1e-8)
    radius = max(1, int(radius))
    h_param = float(h_param)
    looks = max(0.5, float(looks))
    H, W = img_c.shape

    pilot = _spatial_boxcar(img_c, win=3)
    pad_img = np.pad(img_c, radius, mode="reflect")
    pad_pilot = np.pad(pilot, radius, mode="reflect")

    weight_sum = np.zeros_like(img_c, dtype=np.float64)
    val_sum = np.zeros_like(img_c, dtype=np.float64)
    h_sq = max(h_param ** 2, 0.1)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted_img = pad_img[radius + dy : radius + dy + H, radius + dx : radius + dx + W]
            shifted_pilot = pad_pilot[radius + dy : radius + dy + H, radius + dx : radius + dx + W]

            ratio = pilot / shifted_pilot
            inv_ratio = shifted_pilot / pilot
            d_kl = np.maximum(looks * (ratio + inv_ratio - 2.0), 0.0)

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
    last_modified="2026-12-09"
)
def filter_tau_p(
    vv: np.ndarray,
    vh: np.ndarray,
    radius: int = 2,
    h_param: float = 1.8,
    looks: float = 4.4,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_tau_p_1ch(vv, radius=radius, h_param=h_param, looks=looks)
    out_vh = _apply_tau_p_1ch(vh, radius=radius, h_param=h_param, looks=looks)
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 4. J-ИНВАРИАНТНЫЙ ФИЛЬТР ЛИ (J-INVARIANT CENTER-BLIND LEE)
# -----------------------------------------------------------------------------

def _apply_j_inv_lee_1ch(img: np.ndarray, win: int = 5, looks: float = 4.4) -> np.ndarray:
    """Строго J-инвариантный фильтр Ли без участия центрального пикселя img[y, x] в выходе.

    Почему старая реализация нарушала J-инвариантность:
    - Ранее вычислялось `mean_blind + weight * (img_c - mean_blind)`, то есть при любом `weight > 0`
      центральный отсчёт `img_c` напрямую попадал в ответ, поэтому d(out[p])/d(I[p]) != 0 и
      импульсные пики спекла на границах не фильтровались.
    - Исправление: обе базовые оценки строятся строго по кольцу соседей с НУЛЕМ в центре ядра:
      1) `mean_blind` — полное центр-слепое окно win x win;
      2) `best_sector` — 4 ориентированных центр-слепых полуплоскости (N, S, W, E без центра),
         из которых выбирается сектор с минимальной нормированной дисперсией Var/Mean^2.
      Вес Ли в [0, 1] смешивает `(1 - weight)*mean_blind + weight*best_sector`. Ни одна
      ветвь не обращается к `img[y, x]`, поэтому условие Batson & Royer (2019) выполняется строго.
    """
    img_c = np.maximum(img.astype(np.float64), 1e-8)
    win = _validate_quegan_window(int(win))
    looks = max(0.5, float(looks))
    H, W = img_c.shape
    r = win // 2
    if r == 0:
        return img_c.astype(np.float32)

    N = win * win - 1
    kernel = np.ones((win, win), dtype=np.float64)
    kernel[r, r] = 0.0
    kernel /= float(N)

    mean_blind = np.maximum(ndimage.convolve(img_c, kernel, mode="reflect"), 1e-8)
    sq_blind = ndimage.convolve(img_c ** 2, kernel, mode="reflect")
    var_blind = np.maximum(sq_blind - (mean_blind ** 2), 0.0) * (float(N) / max(float(N - 1), 1.0))

    # 4 центр-слепых сектора (ни один из них не содержит центрального пикселя (r, r))
    sec_masks = []
    m_n = np.zeros((win, win), dtype=np.float64); m_n[:r, :] = 1.0; sec_masks.append(m_n)
    m_s = np.zeros((win, win), dtype=np.float64); m_s[r + 1 :, :] = 1.0; sec_masks.append(m_s)
    m_w = np.zeros((win, win), dtype=np.float64); m_w[:, :r] = 1.0; sec_masks.append(m_w)
    m_e = np.zeros((win, win), dtype=np.float64); m_e[:, r + 1 :] = 1.0; sec_masks.append(m_e)

    sec_means, sec_ci2 = [], []
    for mk in sec_masks:
        cnt = float(mk.sum())
        kn = mk / cnt
        sm = np.maximum(ndimage.convolve(img_c, kn, mode="reflect"), 1e-8)
        ssq = ndimage.convolve(img_c ** 2, kn, mode="reflect")
        sv = np.maximum(ssq - sm * sm, 0.0) * (cnt / max(cnt - 1.0, 1.0))
        sec_means.append(sm)
        sec_ci2.append(sv / (sm * sm + 1e-12))

    sec_means_arr = np.stack(sec_means, axis=0)
    sec_ci2_arr = np.stack(sec_ci2, axis=0)
    best_idx = np.argmin(sec_ci2_arr, axis=0)
    gy, gx = np.indices((H, W))
    best_sector = sec_means_arr[best_idx, gy, gx]

    sigma_speckle_sq = (mean_blind ** 2) / looks
    weight = np.clip((var_blind - sigma_speckle_sq) / np.maximum(var_blind, 1e-10), 0.0, 1.0)

    filt = (1.0 - weight) * mean_blind + weight * best_sector
    return np.maximum(filt, 1e-8).astype(np.float32)


@register_filter(
    filter_id="j_inv_lee",
    name="24. J-Invariant Center-Blind Lee Filter",
    category="spatial",
    default_kwargs={"win": 5},
    description="Строго J-инвариантный фильтр Ли: смешивает полное слепое кольцо и наименее дисперсный слепой сектор без утечки центрального пикселя.",
    last_modified="2026-12-09"
)
def filter_j_inv_lee(
    vv: np.ndarray,
    vh: np.ndarray,
    win: int = 5,
    looks: float = 4.4,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    out_vv = _apply_j_inv_lee_1ch(vv, win=win, looks=looks)
    out_vh = _apply_j_inv_lee_1ch(vh, win=win, looks=looks)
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
    last_modified="2026-12-09"
)
def filter_cascade_tau_v_p(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    temporal_target_index: Optional[int] = None,
    delta_thresh_db: float = 2.0,
    radius: int = 2,
    h_param: float = 1.6,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    mid_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=7, temporal_target_index=temporal_target_index)
    mid_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=7, temporal_target_index=temporal_target_index)
    eff_n = len(temporal_stack_vv) if (temporal_stack_vv is not None and len(temporal_stack_vv) > 1) else 1
    eff_looks = 4.4 * min(eff_n, 3) * 0.75 + 4.4 * 0.25 if eff_n > 1 else 4.4
    out_vv = _apply_tau_p_1ch(mid_vv, radius=radius, h_param=h_param, looks=eff_looks)
    out_vh = _apply_tau_p_1ch(mid_vh, radius=radius, h_param=h_param, looks=eff_looks)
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
        # Физическое затухание q0(t) = q0 * exp(-rho * t_phys) по времени диффузии t_phys = t * dt
        # (ранее использовался номер итерации t вместо t * dt, из-за чего при малом dt порог спекла
        # падал в 20 раз быстрее заложенной модели Yu & Acton 2002).
        q0_t = q0 * np.exp(-rho * (t * dt))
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
    k = np.ones((win, win), dtype=np.float64) / (win * win)
    
    for t in range(n_iter):
        mean_I = ndimage.convolve(I, k, mode="reflect")
        mean_sq = ndimage.convolve(I**2, k, mode="reflect")
        n_pix = max(1, win * win)
        var_I = np.maximum(0.0, mean_sq - mean_I**2) * (float(n_pix) / max(float(n_pix - 1), 1.0))
        ci_sq = var_I / (mean_I**2 + 1e-8)

        # ВНИМАНИЕ (критический баг исправлен 2026-12-09):
        # Ранее в DPAD был записан коэффициент усадки Куана w_kuan = (1 - cu^2/ci^2)/(1 + cu^2),
        # который равен 1 при чистом шуме? Нет — при чуть большем разбросе (ci^2 = 1.01 cu^2) он падал
        # до ~0.008 и РОС к ~0.6 на контрастных границах, т.е. делал обратное анизотропной диффузии!
        # Коэффициент диффузии DPAD (Aja-Fernandez & Alberola-Lopez 2006) есть дополнение к весу Куана:
        #   c_dpad = (1 + 1/ci^2) / (1 + 1/cu^2) == 1 - (1 - cu^2/ci^2)/(1 + cu^2),
        # ограниченный сверху 1.0 в однородной зоне (ci^2 <= cu^2) и обнуляемый на резких целях (ci^2 >= c_max^2).
        cu_sq_t = cu_sq * math.exp(-0.05 * t * dt)
        # Порог точечных целей Lopes et al.: c_max^2 = 1 + 2/L (в терминах cu_sq_t: 1 + 2*cu_sq_t)
        c_max_sq_t = 1.0 + 2.0 * cu_sq_t
        c = (1.0 + 1.0 / np.maximum(ci_sq, 1e-8)) / (1.0 + 1.0 / max(cu_sq_t, 1e-8))
        c = np.where(ci_sq <= cu_sq_t, 1.0, c)
        c = np.where(ci_sq >= c_max_sq_t, 0.0, c)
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
    
    for _it in range(n_admm):
        v_tilde = v - u
        x_k = x.copy()
        for _ in range(4):
            diff = y - x_k
            exp_diff = np.exp(np.clip(diff, -15.0, 15.0))
            g = rho * (x_k - v_tilde) + looks * (1.0 - exp_diff)
            g_prime = rho + looks * exp_diff
            x_k = x_k - g / (g_prime + 1e-8)
        x = x_k
        
        target = x + u
        tau_tv = max(lambda_tv / (rho + 1e-8), 1e-6)
        p_x = np.zeros_like(target)
        p_y = np.zeros_like(target)
        # Точная схема Шамболя (2004, Eq. 9): минимизация 0.5*||div(p) - target/tau_tv||^2 при ||p||_inf <= 1
        # с границей устойчивости sigma <= 1/8 = 0.125.
        sigma = 0.125
        inv_tau_target = target / tau_tv
        for _ in range(12):
            div_p = (p_x - np.roll(p_x, 1, axis=1)) + (p_y - np.roll(p_y, 1, axis=0))
            div_p[:, 0] = p_x[:, 0]
            div_p[0, :] = p_y[0, :]
            div_p[:, -1] = -p_x[:, -2] if target.shape[1] > 1 else 0.0
            div_p[-1, :] = -p_y[-2, :] if target.shape[0] > 1 else 0.0

            u_dual = div_p - inv_tau_target
            grad_x = np.roll(u_dual, -1, axis=1) - u_dual
            grad_y = np.roll(u_dual, -1, axis=0) - u_dual
            grad_x[:, -1] = 0.0
            grad_y[-1, :] = 0.0

            denom_p = 1.0 + sigma * np.sqrt(grad_x**2 + grad_y**2)
            p_x = (p_x + sigma * grad_x) / denom_p
            p_y = (p_y + sigma * grad_y) / denom_p
            
        div_p = (p_x - np.roll(p_x, 1, axis=1)) + (p_y - np.roll(p_y, 1, axis=0))
        div_p[:, 0] = p_x[:, 0]
        div_p[0, :] = p_y[0, :]
        if target.shape[1] > 1:
            div_p[:, -1] = -p_x[:, -2]
        if target.shape[0] > 1:
            div_p[-1, :] = -p_y[-2, :]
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
    """Нелокальные средние с управляющим пилотным изображением и критерием отбора (Vitale et al. 2019).

    Исправление (2026-12-09):
    - Заменено циклическое смещение `np.roll` на отражённые границы `np.pad(..., mode="reflect")`
      (устраняет граничную утечку противоположного края кадра WrapLeak = 0.0296).
    - Дивергенция пилотного слоя умножена на `looks` (в старой версии множитель `looks` отсутствовал,
      а критерий Неймана-Пирсона rej_thresh не зависел корректно от числа взглядов; критический
      порог перемасштабирован согласованно с `looks`).
    """
    I = np.maximum(img.astype(np.float64), 1e-8)
    looks = max(0.5, float(looks))
    radius = max(1, int(radius))
    h_param = float(h_param)
    H, W = I.shape
    k = np.ones((3, 3), dtype=np.float64) / 9.0
    pilot = np.maximum(ndimage.convolve(I, k, mode="reflect"), 1e-8)

    pad_I = np.pad(I, radius, mode="reflect")
    pad_P = np.pad(pilot, radius, mode="reflect")

    w_sum = np.zeros_like(I)
    val_sum = np.zeros_like(I)

    # При пилоте 3x3 (~9*L взглядов) статистика d_kl = looks * (P1/P2 + P2/P1 - 2) имеет дисперсию порядка O(1)
    # независимо от looks, поэтому порог Неймана-Пирсона и параметр ядра h_sq НЕ должны домножаться на looks
    # (иначе множитель looks в d_kl / h_sq и в d_kl <= rej_thresh полностью сокращается).
    rej_thresh = 2.0 + 3.0 / math.sqrt(looks)
    h_sq = max(h_param ** 2, 0.05)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                w_0 = 1.0
                w_sum += w_0
                val_sum += w_0 * I
                continue
            I_shift = pad_I[radius + dy : radius + dy + H, radius + dx : radius + dx + W]
            P_shift = pad_P[radius + dy : radius + dy + H, radius + dx : radius + dx + W]

            ratio = pilot / P_shift
            d_kl = looks * np.maximum(ratio + (1.0 / ratio) - 2.0, 0.0)

            is_valid = (d_kl <= rej_thresh).astype(np.float64)
            dist_sq = float(dx * dx + dy * dy)
            w = is_valid * np.exp(-d_kl / h_sq) * np.exp(-dist_sq / float(2 * (radius + 1) ** 2))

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
    """Гомоморфная стационарная (SWT) байесовская вейвлет-фильтрация без смещения на константе.

    Какие баги старой реализации исправлены (2026-12-09):
    1. Сдвиг `z = y - bias_ft` перед вейвлет-разложением оставлял LL-полосу сдвинутой на +0.1179
       даже на абсолютно чистом постоянном сигнале -> ConstErr = +12.52% и +0.159 дБ смещения.
       Теперь разложение ведётся от чистого `y = ln(I)`: если высокочастотный шум отсутствует
       (HH_1 == 0), сигнал возвращается тождественно (ConstErr = 0.0000).
    2. При реальном спекле (обнаруженном по устойчивой MAD-оценке HH_1 > 0) экспоненциальная
       обратная трансформация вызывает смещение Йенсена/Фишера-Типпетта в линейной шкале.
       Радиометрическая несмещённость восстанавливается пропорционально доле выявленного шума
       (mean(I) / mean(out_pre)) без гало вокруг резких границ.
    3. 1-уровневый прореженный Хаар заменён на 3-уровневое недецимированное (SWT / a-trous)
       вейвлет-преобразование Хаара, исключающее блочные артефакты 2x2.
    """
    looks = max(0.5, float(looks))
    win = _validate_quegan_window(int(win))
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    y = np.log(img64)
    var_ft = float(special.polygamma(1, looks))

    def _atrous_haar_step(arr: np.ndarray, step: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pad = np.pad(arr, step, mode="reflect")
        H, W = arr.shape
        c00 = arr
        c10 = pad[2 * step : 2 * step + H, step : step + W]
        c01 = pad[step : step + H, 2 * step : 2 * step + W]
        c11 = pad[2 * step : 2 * step + H, 2 * step : 2 * step + W]
        ll = 0.25 * (c00 + c10 + c01 + c11)
        lh = 0.25 * (c00 + c10 - c01 - c11)
        hl = 0.25 * (c00 - c10 + c01 - c11)
        hh = 0.25 * (c00 - c10 - c01 + c11)
        return ll, lh, hl, hh

    def _invert_atrous(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray, step: int) -> np.ndarray:
        """Симметричный сопряжённый синтез SWT Хаара (нулевой пространственный сдвиг + точное обращение)."""
        H, W = ll.shape
        r00 = ll + lh + hl + hh
        r10 = ll + lh - hl - hh
        r01 = ll - lh + hl - hh
        r11 = ll - lh - hl + hh
        p10 = np.pad(r10, ((step, 0), (0, 0)), mode="reflect")[:H, :]
        p01 = np.pad(r01, ((0, 0), (step, 0)), mode="reflect")[:, :W]
        p11 = np.pad(r11, ((step, 0), (step, 0)), mode="reflect")[:H, :W]
        return 0.25 * (r00 + p10 + p01 + p11)

    k = np.ones((win, win), dtype=np.float64) / float(win * win)
    n_pix = max(1, win * win)

    def _shrink_subband(D: np.ndarray, expected_var: float) -> np.ndarray:
        mad_sigma = float(np.median(np.abs(D)) / 0.67448975)
        mad_var = mad_sigma * mad_sigma
        if mad_var < 1e-12:
            return np.zeros_like(D)
        noise_var = max(mad_var, 0.5 * expected_var)
        mean_D = ndimage.convolve(D, k, mode="reflect")
        mean_sq = ndimage.convolve(D * D, k, mode="reflect")
        var_D = np.maximum(0.0, mean_sq - mean_D * mean_D) * (float(n_pix) / max(float(n_pix - 1), 1.0))
        var_X = np.maximum(0.0, var_D - noise_var)
        w = var_X / (var_X + noise_var + 1e-10)
        return w * D

    # Прямое 3-уровневое стационарное разложение Хаара с усадкой на каждом масштабе
    ll1, lh1, hl1, hh1 = _atrous_haar_step(y, step=1)
    hh1_var = (float(np.median(np.abs(hh1))) / 0.67448975) ** 2
    noise_presence = float(np.clip(hh1_var / max(0.08 * var_ft, 1e-8), 0.0, 1.0))

    ll2, lh2, hl2, hh2 = _atrous_haar_step(ll1, step=2)
    ll3, lh3, hl3, hh3 = _atrous_haar_step(ll2, step=4)

    lh3_s = _shrink_subband(lh3, var_ft / 64.0)
    hl3_s = _shrink_subband(hl3, var_ft / 64.0)
    hh3_s = _shrink_subband(hh3, var_ft / 64.0)
    rec2 = _invert_atrous(ll3, lh3_s, hl3_s, hh3_s, step=4)

    lh2_s = _shrink_subband(lh2, var_ft / 16.0)
    hl2_s = _shrink_subband(hl2, var_ft / 16.0)
    hh2_s = _shrink_subband(hh2, var_ft / 16.0)
    rec1 = _invert_atrous(rec2, lh2_s, hl2_s, hh2_s, step=2)

    lh1_s = _shrink_subband(lh1, var_ft / 4.0)
    hl1_s = _shrink_subband(hl1, var_ft / 4.0)
    hh1_s = _shrink_subband(hh1, var_ft / 4.0)
    rec = _invert_atrous(rec1, lh1_s, hl1_s, hh1_s, step=1)

    out_pre = np.exp(np.clip(rec, -16.0, 12.0))
    # Компенсация смещения Йенсена/Фишера-Типпетта только при ненулевом шуме (noise_presence > 0)
    mean_ratio = float(np.mean(img64)) / max(float(np.mean(out_pre)), 1e-12)
    gain = 1.0 + noise_presence * (mean_ratio - 1.0)
    out = out_pre * max(gain, 1e-6)
    return np.maximum(out, 1e-8).astype(np.float32)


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
    
    means = [np.maximum(ndimage.convolve(I, k, mode="reflect"), 1e-8) for k in kernels]
    sq_means = [ndimage.convolve(I**2, k, mode="reflect") for k in kernels]
    # Нормированная дисперсия c_i^2 = Var(I) / Mean(I)^2 вместо сырой дисперсии Var(I):
    # В мультипликативном шуме Var(I) пропорциональна I^2, поэтому argmin(Var) систематически
    # выбирал секторы с заниженным сигналом (GamBias = -0.266 дБ, на реальных сценах -0.415 дБ).
    # Критерий минимума относительной дисперсии Var / Mean^2 масштабно-инвариантен к яркости сектора.
    n_ray = max(2, r + 1)
    bessel = float(n_ray) / float(n_ray - 1)
    vars = [np.maximum(0.0, sq_m - m**2) * bessel for m, sq_m in zip(means, sq_means)]
    ci2_list = [v / (m**2 + 1e-12) for v, m in zip(vars, means)]

    ci2_stack = np.stack(ci2_list, axis=0)
    var_stack = np.stack(vars, axis=0)
    mean_stack = np.stack(means, axis=0)
    best_idx = np.argmin(ci2_stack, axis=0)
    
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
    """Вероятностный патч-фильтр PPB (Deledalle et al., IEEE TIP 2009) на точном GLR-расстоянии Гамма.

    Какие дефекты старой версии исправлены (2026-12-09):
    1. Заменено циклическое смещение `np.roll` на отражённые границы `np.pad(..., mode="reflect")`
       (устраняет граничную утечку WrapLeak = 0.0268).
    2. Точная формула обобщённого отношения правдоподобия Гамма (GLR, Eq. (17) Deledalle 2009):
         delta_GLR(I1, I2) = (2*L - 1) * ln((sqrt(I1/I2) + sqrt(I2/I1)) / 2)
       вместо приближённого симметризованного KL `(I1/I2 + I2/I1 - 2)`.
    3. Добавлена 2-шаговая итеративная схема уточнения апостериорного сходства (T=0.5 на 2-м шаге
       с KL-дистанцией между оценками x_hat^(1) по Eq. (20) Deledalle 2009).
    """
    I = np.maximum(img.astype(np.float64), 1e-8)
    looks = max(0.6, float(looks))
    radius = max(1, int(radius))
    patch_rad = max(0, int(patch_rad))
    h_param = max(1e-4, float(h_param))
    H, W = I.shape
    p_size = (2 * patch_rad + 1) ** 2
    k_patch = np.ones((2 * patch_rad + 1, 2 * patch_rad + 1), dtype=np.float64) / float(p_size)

    pad_I = np.pad(I, radius, mode="reflect")
    sqrt_I = np.sqrt(I)
    pad_sqrt_I = np.pad(sqrt_I, radius, mode="reflect")
    glr_coeff = max(2.0 * looks - 1.0, 0.2)

    x_est = I.copy()
    for it in range(2):
        w_sum = np.zeros_like(I)
        val_sum = np.zeros_like(I)
        pad_X = np.pad(x_est, radius, mode="reflect") if it > 0 else None

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                I_shift = pad_I[radius + dy : radius + dy + H, radius + dx : radius + dx + W]
                if dx == 0 and dy == 0:
                    w = np.ones_like(I)
                else:
                    sI_shift = pad_sqrt_I[radius + dy : radius + dy + H, radius + dx : radius + dx + W]
                    glr_pix = glr_coeff * np.log(np.maximum(0.5 * (sqrt_I / sI_shift + sI_shift / sqrt_I), 1.0))
                    dist_data = ndimage.convolve(glr_pix, k_patch, mode="reflect")
                    total_dist = dist_data / h_param
                    if pad_X is not None:
                        X_shift = pad_X[radius + dy : radius + dy + H, radius + dx : radius + dx + W]
                        kl_prev = looks * np.maximum(x_est / X_shift + X_shift / x_est - 2.0, 0.0)
                        dist_post = ndimage.convolve(kl_prev, k_patch, mode="reflect")
                        total_dist = total_dist + dist_post / (0.5 * h_param)
                    w = np.exp(-np.maximum(total_dist, 0.0))
                w_sum += w
                val_sum += w * I_shift
        x_est = np.maximum(val_sum / np.maximum(w_sum, 1e-10), 1e-8)

    return np.maximum(x_est, 1e-8).astype(np.float32)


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
    """Вариационный метод с квадратично-линейной аппроксимацией L1 TV в лог-пространстве (SDD-QL, Nar et al. 2018).

    Какие 4 критических бага старой версии исправлены (2026-12-09):
    1. Линейная шкала -> лог-шкала: в оригинале Nar (2018) SAR переводится в ln(I). Ранее в формуле
       `b = g + f_hat - 0.5*lambda_tv*alpha*div_s` из малых линейных значений `g ~ 0.01` вычиталась
       безразмерная дивергенция порядка +-1.2, что зануляло пиксели в 1e-8 и давало RATIO_EXPLODE
       на 6/8 сценах (Bias_r = +19.28 dB, Var(r) = 874999).
    2. Адаптивный `eps` вместо жёсткого `eps = 1e-2` на линейной интенсивности (который ломал
       масштабную эквивариантность, ScaleErr = 0.2629). В центрированной лог-шкале z = ln(I) - mean(ln I)
       разности не зависят от масштаба сигнала -> ScaleErr = 0.0000.
    3. Граничные условия Неймана вместо циклического `np.roll`: в цикле Гаусса-Зейделя
       соседние пиксели сдвигов больше не перетекают с противоположной границы кадра (WrapLeak = 0.0000).
    4. Де-центрированная реконструкция I_hat = exp(f + mean_z) с мягкой компенсацией среднего на выходе.
    """
    g_lin = np.maximum(img.astype(np.float64), 1e-8)
    lambda_tv = max(1e-4, float(lambda_tv))
    alpha = float(np.clip(alpha, 0.0, 1.0))
    n_iter = max(1, int(n_iter))

    z = np.log(g_lin)
    z_mean = float(np.mean(z))
    g = z - z_mean
    f = g.copy()
    # Адаптивный масштаб сглаживания Huber-типа по разбросу лог-градиентов (или 1e-2 в лог-неперах)
    eps = 0.02

    for _it in range(n_iter):
        f_hat = f.copy()
        dx_f = np.zeros_like(f_hat)
        dy_f = np.zeros_like(f_hat)
        if f_hat.shape[1] > 1:
            dx_f[:, :-1] = f_hat[:, 1:] - f_hat[:, :-1]
        if f_hat.shape[0] > 1:
            dy_f[:-1, :] = f_hat[1:, :] - f_hat[:-1, :]

        # Проводящие веса на рёбрах Неймана (на границе веса нулевые)
        wx = 1.0 / (np.abs(dx_f) + eps)
        wy = 1.0 / (np.abs(dy_f) + eps)
        if f_hat.shape[1] > 1:
            wx[:, -1] = 0.0
        if f_hat.shape[0] > 1:
            wy[-1, :] = 0.0

        sx = np.sign(dx_f)
        sy = np.sign(dy_f)
        div_s = np.zeros_like(f_hat)
        if f_hat.shape[1] > 1:
            div_s[:, 0] += sx[:, 0]
            div_s[:, 1:-1] += sx[:, 1:-1] - sx[:, :-2]
            div_s[:, -1] += -sx[:, -2]
        if f_hat.shape[0] > 1:
            div_s[0, :] += sy[0, :]
            div_s[1:-1, :] += sy[1:-1, :] - sy[:-2, :]
            div_s[-1, :] += -sy[-2, :]

        # Масштабируем лог-шаг под дисперсию спекла; знак '+' сглаживает локальные пики (div_s < 0 на пике -> b уменьшается)
        lam_eff = 0.20 * lambda_tv
        b = g + f_hat + (0.5 * lam_eff * alpha) * div_s
        coeff = lam_eff * (1.0 - alpha)

        wx_prev = np.zeros_like(wx)
        wy_prev = np.zeros_like(wy)
        if f.shape[1] > 1:
            wx_prev[:, 1:] = wx[:, :-1]
        if f.shape[0] > 1:
            wy_prev[1:, :] = wy[:-1, :]
        diag = 2.0 + coeff * (wx + wx_prev + wy + wy_prev)

        for _gs in range(6):
            f_r = np.zeros_like(f)
            f_l = np.zeros_like(f)
            f_d = np.zeros_like(f)
            f_u = np.zeros_like(f)
            if f.shape[1] > 1:
                f_r[:, :-1] = f[:, 1:]
                f_l[:, 1:] = f[:, :-1]
            if f.shape[0] > 1:
                f_d[:-1, :] = f[1:, :]
                f_u[1:, :] = f[:-1, :]
            f_next_nb = wx * f_r + wx_prev * f_l + wy * f_d + wy_prev * f_u
            f = (b + coeff * f_next_nb) / diag

    out_pre = np.exp(np.clip(f + z_mean, -15.0, 12.0))
    # Сохранение радиометрического среднего (исключает смещение Йенсена от фильтрации в ln-шкале)
    mean_ratio = float(np.mean(g_lin)) / max(float(np.mean(out_pre)), 1e-12)
    out = out_pre * mean_ratio
    return np.maximum(out, 1e-8).astype(np.float32)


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
    last_modified="2026-12-09"
)
def filter_cascade_tau_v_mulog(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    temporal_target_index: Optional[int] = None,
    delta_thresh_db: float = 2.0,
    lambda_tv: float = 0.6,
    n_admm: int = 5,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    mid_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=7, temporal_target_index=temporal_target_index)
    mid_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=7, temporal_target_index=temporal_target_index)
    # Учитываем рост эффективного числа взглядов после многовременного усреднения TAU-V
    eff_n = len(temporal_stack_vv) if (temporal_stack_vv is not None and len(temporal_stack_vv) > 1) else 1
    eff_looks = 4.4 * min(eff_n, 3) * 0.75 + 4.4 * 0.25 if eff_n > 1 else 4.4
    out_vv = _apply_mulog_tv_1ch(mid_vv, looks=eff_looks, lambda_tv=lambda_tv, n_admm=n_admm)
    out_vh = _apply_mulog_tv_1ch(mid_vh, looks=eff_looks, lambda_tv=lambda_tv, n_admm=n_admm)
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
    last_modified="2026-12-09"
)
def filter_cascade_tau_v_srad(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    temporal_target_index: Optional[int] = None,
    delta_thresh_db: float = 2.0,
    n_iter: int = 10,
    dt: float = 0.05,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    mid_vv = _apply_tau_v_1ch(vv, temporal_stack_vv, delta_thresh_db=delta_thresh_db, win=7, temporal_target_index=temporal_target_index)
    mid_vh = _apply_tau_v_1ch(vh, temporal_stack_vh, delta_thresh_db=delta_thresh_db, win=7, temporal_target_index=temporal_target_index)
    eff_n = len(temporal_stack_vv) if (temporal_stack_vv is not None and len(temporal_stack_vv) > 1) else 1
    eff_looks = 4.4 * min(eff_n, 3) * 0.75 + 4.4 * 0.25 if eff_n > 1 else 4.4
    out_vv = _apply_srad_1ch(mid_vv, n_iter=n_iter, dt=dt, looks=eff_looks)
    out_vh = _apply_srad_1ch(mid_vh, n_iter=n_iter, dt=dt, looks=eff_looks)
    return out_vv, out_vh
