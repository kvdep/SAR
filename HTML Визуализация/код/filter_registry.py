# -*- coding: utf-8 -*-
"""Единый модульный реестр алгоритмов фильтрации радиолокационных изображений (SAR).
Реализует паттерн Registry / Plugin Architecture для простого добавления любых новых
пространственных, вариационных, нейросетевых, матричных и многовременных методов.

Поддерживает двухвекторную систему оценки качества:
1. Классические локальные метрики (ENL, EPI, Bias, SSI, SMPI, Var(r), PSNR, SSIM).
2. Объективная система трех судей (Судья 1: невязка и автокорреляция остатка;
   Судья 2: несмещенный логарифмический риск MSE без эталона; Судья 3: стабильность во времени).
Каждый алгоритм хранит дату своего последнего изменения для обеспечения воспроизводимости.
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import matplotlib.cm as cm
import matplotlib as mpl
import numpy as np
import scipy.ndimage as ndimage
import scipy.special as special
import torch
import torch.nn as nn
from PIL import Image

try:
    from .config import WEIGHTS_DIR, WEBP_QUALITY
except ImportError:
    from config import WEIGHTS_DIR, WEBP_QUALITY


# -----------------------------------------------------------------------------
# 1. СПЕЦИФИКАЦИЯ И РЕЕСТР ФИЛЬТРОВ
# -----------------------------------------------------------------------------

class FilterSpec:
    """Метаданные и исполняемый интерфейс зарегистрированного алгоритма фильтрации."""
    def __init__(
        self,
        filter_id: str,
        name: str,
        category: str,
        func: Callable[..., Tuple[np.ndarray, np.ndarray]],
        default_kwargs: Optional[Dict[str, Any]] = None,
        is_gpu: bool = False,
        description: str = "",
        last_modified: str = "2026-10-15",
    ):
        self.filter_id = filter_id
        self.name = name
        self.category = category  # "raw", "spatial", "variational", "dl", "matrix", "cascade", "multitemp"
        self.func = func
        self.default_kwargs = default_kwargs or {}
        self.is_gpu = is_gpu
        self.description = description
        self.last_modified = last_modified

    def execute(self, vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
        merged_kwargs = {**self.default_kwargs, **kwargs}
        return self.func(vv, vh, **merged_kwargs)


class FilterRegistry:
    """Глобальный синглтон-реестр алгоритмов фильтрации."""
    _registry: Dict[str, FilterSpec] = {}

    @classmethod
    def register(
        cls,
        filter_id: str,
        name: str,
        category: str = "spatial",
        default_kwargs: Optional[Dict[str, Any]] = None,
        is_gpu: bool = False,
        description: str = "",
        last_modified: str = "2026-10-15",
    ):
        """Декоратор регистрации алгоритма фильтрации в реестре."""
        def decorator(func: Callable[..., Tuple[np.ndarray, np.ndarray]]):
            spec = FilterSpec(
                filter_id=filter_id,
                name=name,
                category=category,
                func=func,
                default_kwargs=default_kwargs,
                is_gpu=is_gpu,
                description=description,
                last_modified=last_modified,
            )
            cls._registry[filter_id] = spec
            return func
        return decorator

    @classmethod
    def get(cls, filter_id: str) -> FilterSpec:
        if filter_id not in cls._registry:
            raise KeyError(f"Неизвестный фильтр: '{filter_id}'. Доступны: {list(cls._registry.keys())}")
        return cls._registry[filter_id]

    @classmethod
    def list_all(cls) -> Dict[str, FilterSpec]:
        return cls._registry

    @classmethod
    def get_metadata(cls) -> List[Dict[str, Any]]:
        """Возвращает структурированный список фильтров с метаданными и датой модификации."""
        res = []
        for fid, spec in cls._registry.items():
            res.append({
                "id": fid,
                "name": spec.name,
                "category": spec.category,
                "default_kwargs": spec.default_kwargs,
                "is_gpu": spec.is_gpu,
                "description": spec.description,
                "last_modified": spec.last_modified,
            })
        return res


register_filter = FilterRegistry.register


# -----------------------------------------------------------------------------
# 2. МАТЕМАТИЧЕСКИЕ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# -----------------------------------------------------------------------------

def trigamma(x: float) -> float:
    """Тригамма-функция psi_1(x) = d^2/dx^2 ln Gamma(x), теоретическая дисперсия лог-спекла."""
    return float(special.polygamma(1, x))


def digamma(x: float) -> float:
    """Дигамма-функция psi(x) = d/dx ln Gamma(x)."""
    return float(special.digamma(x))


def estimate_looks_from_var(log_var: float) -> float:
    """Численное обращение тригамма-функции psi_1(L) = log_var для L in [0.5, 50.0]."""
    low, high = 0.5, 50.0
    for _ in range(50):
        mid = 0.5 * (low + high)
        if trigamma(mid) > log_var:
            low = mid
        else:
            high = mid
    return float(0.5 * (low + high))


def compute_autocorr_lag1(arr: np.ndarray) -> float:
    """Вычисляет коэффициент автокорреляции Пирсона на сдвиге 1 пиксель по столбцам."""
    H, W = arr.shape
    y1 = arr[:, :W - 1]
    y2 = arr[:, 1:]
    m1, m2 = float(np.mean(y1)), float(np.mean(y2))
    s1, s2 = float(np.std(y1)), float(np.std(y2))
    if s1 < 1e-9 or s2 < 1e-9:
        return 0.0
    return float(np.mean((y1 - m1) * (y2 - m2)) / (s1 * s2))


def compute_morans_i(arr: np.ndarray) -> float:
    """Вычисляет глобальный индекс пространственной автокорреляции Морана I для 4-связной решетки."""
    H, W = arr.shape
    N = H * W
    if N < 4:
        return 0.0
    z = arr.astype(np.float64) - float(np.mean(arr))
    denom = float(np.sum(z * z))
    if denom < 1e-12:
        return 0.0
    # 4-связность (горизонтальные и вертикальные соседи, симметричная матрица весов)
    horiz = float(np.sum(z[:, :-1] * z[:, 1:]))
    vert = float(np.sum(z[:-1, :] * z[1:, :]))
    num = 2.0 * (horiz + vert)
    s0 = 2.0 * (H * (W - 1) + (H - 1) * W)
    if s0 <= 0:
        return 0.0
    return float((N / s0) * (num / denom))


# -----------------------------------------------------------------------------
# 3. ВЫЧИСЛЕНИЕ ВЕКТОРА МЕТРИК КАЧЕСТВА SAR (СТАРЫЕ + СУДЬИ)
# -----------------------------------------------------------------------------

def compute_metrics(
    raw_lin: np.ndarray,
    filt_lin: np.ndarray,
    gt_lin: Optional[np.ndarray] = None,
    looks: float = 4.4,
    ref2_lin: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Вычисляет полный вектор показателей фильтрации радиолокационных изображений.
    
    1. Классические локальные метрики:
       - enl: mu^2 / var на центральном патче 30% x 30%
       - epi: sum(|grad(filt)|) / sum(|grad(raw)|)
       - bias_db: 10 * log10(mu(filt) / mu(raw))
       - ssi: (std(filt)/mu(filt)) / (std(raw)/mu(raw))
       - smpi: Q * var(filt) / var(raw), Q = 1 + |mu_raw - mu_filt|
       - ratio_var: var(raw / filt)
       - psnr, ssim: относительно эталона gt_lin (при наличии)
       
    2. Объективная система трех судей:
       - looks_est: оценка L по паре дат или по однородной области
       - judge1_bias_db: 10 * log10(mean(raw / filt)) (идеал: 0.00 дБ)
       - judge1_var_ln_r: Var(ln(raw / filt))
       - judge1_psi1_target: psi_1(L_est)
       - judge1_d_rho: rho_r(1) - rho_S(1) (отклонение автокорреляции)
       - judge1_status: категориальный статус ("PASS", "UNDER_SMOOTH", "OVER_SMOOTH", "IDENTITY_DEGEN", etc.)
       - judge2_mse_ln: несмещенная оценка лог-MSE по независимому снимку ref2_lin
       - judge2_rmse_pct: относительная погрешность sqrt(MSE_ln) в процентах
    """
    raw_c = np.maximum(raw_lin.astype(np.float64), 1e-8)
    filt_c = np.maximum(filt_lin.astype(np.float64), 1e-8)
    h, w = raw_c.shape

    # --- 1. КЛАССИЧЕСКИЕ МЕТРИКИ ---
    # 1.1. ENL по центральному квадрату
    r0, r1 = int(h * 0.35), int(h * 0.65)
    c0, c1 = int(w * 0.35), int(w * 0.65)
    patch = filt_c[r0:r1, c0:c1]
    m_p = float(np.mean(patch))
    v_p = float(np.var(patch))
    enl = float((m_p ** 2) / max(v_p, 1e-10))

    # 1.2. EPI (сохранение перепадов Собеля)
    sobel_v = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_h = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    g_raw = np.abs(ndimage.convolve(raw_c, sobel_v)) + np.abs(ndimage.convolve(raw_c, sobel_h))
    g_filt = np.abs(ndimage.convolve(filt_c, sobel_v)) + np.abs(ndimage.convolve(filt_c, sobel_h))
    epi = float(np.sum(g_filt) / max(np.sum(g_raw), 1e-10))

    # 1.3. Bias (радиометрическое смещение среднего)
    mean_raw = float(np.mean(raw_c))
    mean_filt = float(np.mean(filt_c))
    bias_db = float(10.0 * np.log10(max(mean_filt, 1e-10) / max(mean_raw, 1e-10)))

    # 1.4. SSI и SMPI
    std_raw = float(np.std(raw_c))
    std_filt = float(np.std(filt_c))
    ssi = float((std_filt / max(mean_filt, 1e-10)) / max(std_raw / max(mean_raw, 1e-10), 1e-10))
    q = 1.0 + abs(mean_raw - mean_filt)
    smpi = float(q * np.var(filt_c) / max(np.var(raw_c), 1e-10))

    # 1.5. Дисперсия и индекс Морана I растра отношения r = I / I_hat
    ratio = raw_c / filt_c
    ratio_var = float(np.var(ratio))
    moran_i = compute_morans_i(ratio)

    res: Dict[str, Any] = {
        "enl": round(enl, 2),
        "epi": round(epi, 3),
        "bias_db": round(bias_db, 3),
        "ssi": round(ssi, 3),
        "smpi": round(smpi, 3),
        "ratio_var": round(min(ratio_var, 999999.0), 3),
        "moran_i": round(moran_i, 4),
        "time_ms": 0.0,
    }

    # 1.6. PSNR и SSIM при наличии Ground Truth
    if gt_lin is not None and gt_lin.shape == filt_lin.shape:
        gt_c = np.maximum(gt_lin.astype(np.float64), 1e-8)
        max_val = float(np.percentile(gt_c, 99.5))
        mse = float(np.mean((gt_c - filt_c) ** 2))
        psnr = float(10.0 * np.log10((max_val ** 2) / max(mse, 1e-12)))

        mu_x = float(np.mean(gt_c))
        mu_y = float(np.mean(filt_c))
        var_x = float(np.var(gt_c))
        var_y = float(np.var(filt_c))
        cov_xy = float(np.mean((gt_c - mu_x) * (filt_c - mu_y)))

        c_ssim1 = (0.01 * max_val) ** 2
        c_ssim2 = (0.03 * max_val) ** 2
        ssim = float(((2 * mu_x * mu_y + c_ssim1) * (2 * cov_xy + c_ssim2)) /
                     ((mu_x ** 2 + mu_y ** 2 + c_ssim1) * (var_x + var_y + c_ssim2)))

        res["psnr"] = round(psnr, 2)
        res["ssim"] = round(ssim, 3)

    # --- 2. ОБЪЕКТИВНАЯ СИСТЕМА СУДЕЙ ---
    # Оценка числа взглядов L
    if ref2_lin is not None and ref2_lin.shape == raw_c.shape:
        ref2_c = np.maximum(ref2_lin.astype(np.float64), 1e-8)
        diff_ln = np.log(raw_c) - np.log(ref2_c)
        iqr = float(np.percentile(diff_ln, 75) - np.percentile(diff_ln, 25))
        sigma_diff = iqr / 1.34896
        l_est = estimate_looks_from_var((sigma_diff ** 2) / 2.0)
    else:
        # Оценка по лог-дисперсии однородного патча сырого снимка
        p_raw = raw_c[r0:r1, c0:c1]
        v_log_raw = float(np.var(np.log(p_raw)))
        l_est = estimate_looks_from_var(v_log_raw) if v_log_raw > 0.02 else looks

    l_est = max(0.8, min(l_est, 30.0))
    res["looks_est"] = round(l_est, 2)

    # Судья 1: Невязка и автокорреляция остатка
    mean_r = float(np.mean(ratio))
    j1_bias_db = float(10.0 * np.log10(max(mean_r, 1e-10)))
    log_r = np.log(np.maximum(ratio, 1e-8))
    j1_var_ln_r = float(np.var(log_r))
    psi1_target = trigamma(l_est)
    
    # Автокорреляция остатка на сдвиге (0, 1)
    rho_r = compute_autocorr_lag1(ratio)
    # Опорная автокорреляция спекла Sentinel-1 IW GRD (паспортная: ~0.38)
    rho_s = 0.38
    j1_d_rho = float(rho_r - rho_s)

    # Диагностика и фильтрация брака Судьей 1:
    if j1_var_ln_r < 0.10 * psi1_target:
        j1_status = "IDENTITY_DEGEN"   # Нейросеть выродилась в тождество f(x) = x
    elif ratio_var > 100.0 or mean_r > 5.0 or np.isnan(ratio_var):
        j1_status = "RATIO_EXPLODE"    # Взрыв дисперсии из-за сингулярности знаменателя
    elif abs(j1_bias_db) > 0.50:
        j1_status = "BIAS_FAIL"        # Смещение среднего остатка превышает 0.5 дБ
    elif j1_d_rho < -0.15:
        j1_status = "UNDER_SMOOTH"     # Недосглаживание (коррелированный шум остался в кадре)
    elif j1_d_rho > +0.10:
        j1_status = "OVER_SMOOTH"      # Пересглаживание (контуры просочились в остаток)
    else:
        j1_status = "PASS"

    res["judge1_bias_db"] = round(j1_bias_db, 3)
    res["judge1_var_ln_r"] = round(j1_var_ln_r, 4)
    res["judge1_psi1_target"] = round(psi1_target, 4)
    res["judge1_d_rho"] = round(j1_d_rho, 4)
    res["judge1_status"] = j1_status

    # Судья 2: Оценка истинного логарифмического риска MSE по независимой второй дате
    shift_l = digamma(l_est) - np.log(l_est)
    if ref2_lin is not None and ref2_lin.shape == raw_c.shape:
        ref2_c = np.maximum(ref2_lin.astype(np.float64), 1e-8)
        # MSE_ln = mean[(ln(I2) - ln(I_hat) - shift_l)^2] - psi_1(l_est)
        diff_sq = (np.log(ref2_c) - np.log(filt_c) - shift_l) ** 2
        j2_mse_ln = float(np.mean(diff_sq) - psi1_target)
        res["judge2_mse_ln"] = round(j2_mse_ln, 4)
        res["judge2_rmse_pct"] = round(math.sqrt(max(j2_mse_ln, 0.0)) * 100.0, 2)
    else:
        # Режим одной даты: J-инвариантная оценка риска (исключение окна 3х3)
        kernel_blind = np.ones((3, 3), dtype=np.float64) / 8.0
        kernel_blind[1, 1] = 0.0
        blind_mean = np.maximum(ndimage.convolve(raw_c, kernel_blind), 1e-8)
        diff_blind = (np.log(raw_c) - np.log(blind_mean) - shift_l) ** 2
        j2_mse_blind = float(np.mean(diff_blind) - psi1_target)
        res["judge2_mse_ln"] = round(j2_mse_blind, 4)
        res["judge2_rmse_pct"] = round(math.sqrt(max(j2_mse_blind, 0.0)) * 100.0, 2)

    return res


# -----------------------------------------------------------------------------
# 4. ФУНКЦИИ КОДИРОВАНИЯ ИЗОБРАЖЕНИЙ В BASE64 (WebP и PNG)
# -----------------------------------------------------------------------------

def array_to_webp_base64(
    arr: np.ndarray,
    vmin: float,
    vmax: float,
    cmap_name: str = "gray",
    quality: int = WEBP_QUALITY,
    max_dim: Optional[int] = None
) -> str:
    """Кодирует двумерный массив в base64 строку формата WebP с заданным качеством."""
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    if cmap_name == "gray":
        u8 = (norm * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="L")
    else:
        cmap = mpl.colormaps[cmap_name] if hasattr(mpl, "colormaps") else cm.get_cmap(cmap_name)
        rgba = cmap(norm)
        u8 = (rgba * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="RGBA")

    if max_dim is not None:
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img = img.resize((nw, nh), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def rgb_composite_webp_base64(
    vv_db: np.ndarray,
    vh_db: np.ndarray,
    ratio_db: np.ndarray,
    quality: int = WEBP_QUALITY,
    max_dim: Optional[int] = None
) -> str:
    """Формирует калиброванный псевдоцветной трехканальный композит SAR: R=VV, G=VH, B=|VV-VH|."""
    r = np.clip((vv_db - (-18.0)) / (-2.0 - (-18.0)), 0.0, 1.0)
    g = np.clip((vh_db - (-24.0)) / (-8.0 - (-24.0)), 0.0, 1.0)
    b = np.clip((ratio_db - 2.0) / (14.0 - 2.0), 0.0, 1.0)

    rgb = np.stack([np.nan_to_num(r), np.nan_to_num(g), np.nan_to_num(b)], axis=-1)
    u8 = (rgb * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")

    if max_dim is not None:
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            img = img.resize((nw, nh), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def array_to_png_base64(
    arr: np.ndarray,
    vmin: float,
    vmax: float,
    cmap_name: str = "gray"
) -> str:
    """Кодирует массив в PNG base64 (для передачи растров в интерактивном режиме)."""
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    if cmap_name == "gray":
        u8 = (norm * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="L")
    else:
        cmap = mpl.colormaps[cmap_name] if hasattr(mpl, "colormaps") else cm.get_cmap(cmap_name)
        rgba = cmap(norm)
        u8 = (rgba * 255.0).astype(np.uint8)
        img = Image.fromarray(u8, mode="RGBA")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def rgb_composite_base64(
    vv_db: np.ndarray,
    vh_db: np.ndarray,
    ratio_db: np.ndarray
) -> str:
    """Формирует калиброванный RGB композит в формате PNG."""
    r = np.clip((vv_db - (-18.0)) / (-2.0 - (-18.0)), 0.0, 1.0)
    g = np.clip((vh_db - (-24.0)) / (-8.0 - (-24.0)), 0.0, 1.0)
    b = np.clip((ratio_db - 2.0) / (14.0 - 2.0), 0.0, 1.0)

    rgb = np.stack([np.nan_to_num(r), np.nan_to_num(g), np.nan_to_num(b)], axis=-1)
    u8 = (rgb * 255.0).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def benchmark_filter(
    spec: FilterSpec,
    vv: np.ndarray,
    vh: np.ndarray,
    n_runs: int = 3
) -> float:
    """Измеряет среднее время выполнения алгоритма в миллисекундах."""
    times = []
    # Прогревочный прогон
    try:
        spec.execute(vv, vh)
    except Exception:
        return 0.0

    for _ in range(max(1, n_runs)):
        t0 = time.perf_counter()
        spec.execute(vv, vh)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return round(float(np.median(times)), 2)
