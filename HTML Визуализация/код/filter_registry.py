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
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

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


SAR_NODATA_EPS = 1e-5  # Порог отсечения nodata-заполнения Sentinel-1 (в seasons_*.npz пустые области заполнены 1e-6)


def build_valid_sar_mask(*arrays: Optional[np.ndarray], nodata_eps: float = SAR_NODATA_EPS) -> np.ndarray:
    """Строит маску валидных пикселей SAR, исключая NaN/Inf и nodata-заполнение (<= 1e-5).

    Почему это критично:
    - В многосезонных растрах Sentinel-1 области за краем орбиты или после репроекции заполнены 1e-6:
      на water срез spring содержит 71.47% таких пикселей, на rome winter/summer — 36.09%/36.91%,
      на mountain autumn — 4.02%.
    - Без этой маски (ln(1e-6) - ln(0.1))^2 ~ 132 давало 97.4% среднего MSE_ln по 8 сценам,
      опускало looks_est в клип 0.80 (psi_1=2.30 вместо ~0.25) и давало преимущество моделям
      со взрывом интенсивности на нулях (mer_res).
    - Для синтетических тестов с малыми положительными числами без пустых полей (если >1e-5 пуст)
      выполняется безопасный откат к маске `np.isfinite(a) & (a > 0)`.
    """
    present = [np.asarray(a, dtype=np.float64) for a in arrays if a is not None]
    if not present:
        raise ValueError("build_valid_sar_mask требует хотя бы один массив")
    shape = present[0].shape
    finite_pos = np.ones(shape, dtype=bool)
    strict = np.ones(shape, dtype=bool)
    for arr in present:
        if arr.shape != shape:
            raise ValueError(f"Несовместимые формы массивов в маске: {arr.shape} vs {shape}")
        finite_pos &= np.isfinite(arr) & (arr > 0.0)
        strict &= np.isfinite(arr) & (arr > nodata_eps)
    if int(np.count_nonzero(strict)) >= min(16, strict.size):
        return strict
    return finite_pos


def compute_autocorr_lag1(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Вычисляет изотропную автокорреляцию Пирсона остатка на сдвиге 1 px (0.5*(rho_horiz + rho_vert)).

    Ранее функция брала только сдвиг по столбцам и не поддерживала маску валидных пикселей,
    из-за чего резкие границы nodata-заполнения (1e-6 -> 0.1) искусственно завышали автокорреляцию до ~1.0.
    """
    H, W = arr.shape
    a = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(a) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(a))

    def _pair_corr(x: np.ndarray, y: np.ndarray, pm: np.ndarray) -> Optional[float]:
        cnt = int(np.count_nonzero(pm))
        if cnt < 4:
            return None
        xv = x[pm]
        yv = y[pm]
        mx, my = float(np.mean(xv)), float(np.mean(yv))
        sx, sy = float(np.std(xv)), float(np.std(yv))
        if sx < 1e-9 or sy < 1e-9:
            return 0.0
        return float(np.mean((xv - mx) * (yv - my)) / (sx * sy))

    corrs: List[float] = []
    if W > 1:
        ch = _pair_corr(a[:, :-1], a[:, 1:], m[:, :-1] & m[:, 1:])
        if ch is not None:
            corrs.append(ch)
    if H > 1:
        cv = _pair_corr(a[:-1, :], a[1:, :], m[:-1, :] & m[1:, :])
        if cv is not None:
            corrs.append(cv)
    return float(np.mean(corrs)) if corrs else 0.0


def compute_morans_i(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Вычисляет глобальный индекс пространственной автокорреляции Морана I для 4-связной решетки.

    При передаче mask учитываются только валидные пиксели и смежные пары (i, j) внутри маски,
    чтобы ступеньки nodata-границ не имитировали утечку структуры сцены в остаток.
    """
    H, W = arr.shape
    a = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(a) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(a))
    N = int(np.count_nonzero(m))
    if N < 4:
        return 0.0
    mu = float(np.mean(a[m]))
    z = np.where(m, a - mu, 0.0)
    denom = float(np.sum(z[m] * z[m]))
    if denom < 1e-12:
        return 0.0

    pair_h = (m[:, :-1] & m[:, 1:]) if W > 1 else np.zeros((0, 0), dtype=bool)
    pair_v = (m[:-1, :] & m[1:, :]) if H > 1 else np.zeros((0, 0), dtype=bool)
    horiz = float(np.sum((z[:, :-1] * z[:, 1:])[pair_h])) if W > 1 else 0.0
    vert = float(np.sum((z[:-1, :] * z[1:, :])[pair_v])) if H > 1 else 0.0
    num = 2.0 * (horiz + vert)
    s0 = 2.0 * float(np.count_nonzero(pair_h) + np.count_nonzero(pair_v))
    if s0 <= 0:
        return 0.0
    return float((N / s0) * (num / denom))


def compute_judge1_score(
    j1_bias_db: float,
    j1_var_ln_r: float,
    psi1_target: float,
    j1_d_rho: float,
    ratio_var: float,
    mean_r: float,
) -> float:
    """Непрерывная оценка согласованности остатка Судьи 1 в диапазоне [0.0, 1.0] (больше = лучше).

    Почему введена непрерывная оценка вместо опоры только на моду дискретного статуса:
    - При агрегации по 8 сценам дискретные статусы часто дают ничью (например, 3 PASS + 3 OVER_SMOOTH
      + 2 IDENTITY_DEGEN у tau_p), из-за чего произвольный tie-break меняет место метода в таблице.
    - Формула переводит нарушения всех четырёх условий Судьи 1 в единую нормированную шкалу
      (0 = точное выполнение физики спекла, 1 = выход на пороговую границу брака):
        e_bias = |Bias_r| / 0.50
        e_rho  = d_rho / 0.10 (при d_rho >= 0) или |d_rho| / 0.15 (при d_rho < 0)
        e_var  = |ln(max(Var(ln r) / psi1_target, 1e-6))| / ln(10)
        e_expl = max(0, (Var(r) - 10) / 90, (mean(r) - 1.5) / 3.5)
      Итог: S_1 = 1 / (1 + sqrt(e_bias^2 + e_rho^2 + e_var^2 + e_expl^2)).
    """
    vals = (j1_bias_db, j1_var_ln_r, psi1_target, j1_d_rho, ratio_var, mean_r)
    if not all(math.isfinite(float(v)) for v in vals):
        return 0.0
    e_bias = abs(float(j1_bias_db)) / 0.50
    e_rho = (float(j1_d_rho) / 0.10) if j1_d_rho >= 0.0 else (abs(float(j1_d_rho)) / 0.15)
    ratio_var_ln = max(float(j1_var_ln_r) / max(float(psi1_target), 1e-8), 1e-6)
    e_var = abs(math.log(ratio_var_ln)) / math.log(10.0)
    e_expl = max(0.0, (float(ratio_var) - 10.0) / 90.0, (float(mean_r) - 1.5) / 3.5)
    err = math.sqrt(e_bias * e_bias + e_rho * e_rho + e_var * e_var + e_expl * e_expl)
    return float(1.0 / (1.0 + err))


def aggregate_judge1_summary(
    statuses: Sequence[str],
    scores: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Детерминированно агрегирует вердикты и непрерывные скоры Судьи 1 по набору сцен.

    Исключает произвольное разрешение ничьей:
    - Если один статус строго лидирует по частоте (> второго по частоте), он остаётся в `judge1_status`.
    - При равенстве максимальных частот (например, 3 PASS и 3 OVER_SMOOTH) возвращается `MIXED`,
      а ранг метода отражается непрерывными полями `judge1_score` и `judge1_pass_rate` без
      искусственного перескока в PASS или в худшую из ничейных категорий.
    """
    clean_statuses = [str(s or "N/A") for s in statuses]
    n_total = len(clean_statuses)
    if n_total == 0:
        return {
            "judge1_status": "N/A",
            "judge1_score": 0.0,
            "judge1_pass_rate": 0.0,
            "judge1_pass_count": 0,
            "judge1_scene_count": 0,
        }
    counts = Counter(clean_statuses)
    max_freq = max(counts.values())
    leaders = sorted(k for k, v in counts.items() if v == max_freq)
    agg_status = leaders[0] if len(leaders) == 1 else "MIXED"
    pass_count = int(counts.get("PASS", 0))
    mean_score = float(np.mean([float(s) for s in scores])) if scores else (pass_count / float(n_total))
    return {
        "judge1_status": agg_status,
        "judge1_score": mean_score,
        "judge1_pass_rate": pass_count / float(n_total),
        "judge1_pass_count": pass_count,
        "judge1_scene_count": n_total,
    }


def _find_homogeneous_patch_bounds(raw_c: np.ndarray, valid_mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Выбирает самый однородный валидный квадрат на сыром растре по минимуму дисперсии ln(I_raw).

    Почему это важно:
    - Старый код всегда брал центральные 30%x30% (0.35H:0.65H), где на городских, горных и водных
      сценах почти всегда проходят границы и точечные цели, из-за чего ENL на сыром S1 падал до 0.76.
    - Выбор окна определяется исключительно по raw_c + valid_mask, поэтому одинаков для всех фильтров сцены.
    """
    h, w = raw_c.shape
    ps = min(32, max(8, h // 4), max(8, w // 4))
    if h < 8 or w < 8:
        return 0, h, 0, w
    stride = max(4, ps // 4)
    log_raw = np.log(np.maximum(raw_c, 1e-8))
    best_var = float("inf")
    best_bounds: Optional[Tuple[int, int, int, int]] = None
    for y0 in range(0, h - ps + 1, stride):
        y1 = y0 + ps
        for x0 in range(0, w - ps + 1, stride):
            x1 = x0 + ps
            m_sub = valid_mask[y0:y1, x0:x1]
            if float(np.mean(m_sub)) < 0.98:
                continue
            v_loc = float(np.var(log_raw[y0:y1, x0:x1][m_sub]))
            if math.isfinite(v_loc) and v_loc < best_var:
                best_var = v_loc
                best_bounds = (y0, y1, x0, x1)
    if best_bounds is not None:
        return best_bounds
    return int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.65)), int(w * 0.35), max(int(w * 0.35) + 1, int(w * 0.65))


# -----------------------------------------------------------------------------
# 3. ВЫЧИСЛЕНИЕ ВЕКТОРА МЕТРИК КАЧЕСТВА SAR (СТАРЫЕ + СУДЬИ)
# -----------------------------------------------------------------------------

def compute_metrics(
    raw_lin: np.ndarray,
    filt_lin: np.ndarray,
    gt_lin: Optional[np.ndarray] = None,
    looks: float = 4.4,
    ref2_lin: Optional[np.ndarray] = None,
    raw_vh: Optional[np.ndarray] = None,
    filt_vh: Optional[np.ndarray] = None,
    ref2_vh: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Вычисляет полный вектор показателей фильтрации радиолокационных изображений (VV и опционально VH).

    Ключевые инварианты корректной проверки (обновление 2026-12-09):
    1. Исключение nodata-заполнения (<= 1e-5) через build_valid_sar_mask, иначе пустые края
       орбит (71.47% на water, 36.91% на rome) дают 97.4% среднего MSE_ln и занижают L_est в клип 0.80.
    2. Оценка ENL проводится на самом однородном валидном квадрате сырого растра (одинаковом для
       всех фильтров одной сцены), а не на фиксированном центре с границами застройки/берегов.
    3. Судья 1 возвращает не только дискретный статус, но и непрерывный скор `judge1_score` [0..1]
       плюс изотропную автокорреляцию остатка по строкам и столбцам.
    4. Однодатовый режим Судьи 2 (`ref2_lin is None`) оценивает именно выход `filt_c` против
       диагонально сдвинутых отсчётов (+-2, +-2) px, а не игнорирует фильтр как раньше.
    5. При передаче пары `(raw_vh, filt_vh)` проверяется также кросс-поляризованный канал VH
       (отлавливает перетекание границ VV->VH как в старом joint_ftv).
    6. На реальных полигонах Sentinel-1 эталонов `vv_gt`/`vh_gt` не существует; `gt_lin`
       заполняется только внешними эталонами (статейные бенчмарки / синтетические тесты).
    """
    raw_arr = np.asarray(raw_lin, dtype=np.float64)
    filt_arr = np.asarray(filt_lin, dtype=np.float64)
    valid_mask = build_valid_sar_mask(raw_arr)
    raw_c = np.maximum(np.where(np.isfinite(raw_arr), raw_arr, 1e-8), 1e-8)
    filt_c = np.maximum(np.where(np.isfinite(filt_arr), filt_arr, 1e-8), 1e-8)
    h, w = raw_c.shape

    # --- 1. КЛАССИЧЕСКИЕ МЕТРИКИ ---
    # 1.1. ENL по самому однородному валидному квадрату сырого снимка (единому для всех фильтров сцены)
    r0, r1, c0, c1 = _find_homogeneous_patch_bounds(raw_c, valid_mask)
    m_patch = valid_mask[r0:r1, c0:c1]
    patch = filt_c[r0:r1, c0:c1][m_patch] if np.any(m_patch) else filt_c[r0:r1, c0:c1]
    m_p = float(np.mean(patch))
    v_p = float(np.var(patch))
    enl = float((m_p ** 2) / max(v_p, 1e-10))

    # 1.2. EPI (сохранение перепадов Собеля 3x3 строго внутри валидной маски без nodata-ступенек)
    sobel_v = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_h = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float64)
    g_raw = np.abs(ndimage.convolve(raw_c, sobel_v)) + np.abs(ndimage.convolve(raw_c, sobel_h))
    g_filt = np.abs(ndimage.convolve(filt_c, sobel_v)) + np.abs(ndimage.convolve(filt_c, sobel_h))
    if h >= 3 and w >= 3:
        epi_mask = ndimage.minimum_filter(valid_mask.astype(np.uint8), size=3, mode="nearest") == 1
        if int(np.count_nonzero(epi_mask)) < 4:
            epi_mask = valid_mask
    else:
        epi_mask = valid_mask
    epi = float(np.sum(g_filt[epi_mask]) / max(float(np.sum(g_raw[epi_mask])), 1e-10))

    # 1.3. Bias (радиометрическое смещение среднего на валидной маске)
    raw_v = raw_c[valid_mask]
    filt_v = filt_c[valid_mask]
    mean_raw = float(np.mean(raw_v))
    mean_filt = float(np.mean(filt_v))
    bias_db = float(10.0 * np.log10(max(mean_filt, 1e-10) / max(mean_raw, 1e-10)))

    # 1.4. SSI и SMPI на валидной маске
    std_raw = float(np.std(raw_v))
    std_filt = float(np.std(filt_v))
    ssi = float((std_filt / max(mean_filt, 1e-10)) / max(std_raw / max(mean_raw, 1e-10), 1e-10))
    q = 1.0 + abs(mean_raw - mean_filt)
    smpi = float(q * float(np.var(filt_v)) / max(float(np.var(raw_v)), 1e-10))

    # 1.5. Дисперсия и индекс Морана I растра отношения r = I / I_hat на валидной маске
    ratio = raw_c / filt_c
    ratio_v = ratio[valid_mask]
    ratio_var = float(np.var(ratio_v))
    moran_i = compute_morans_i(ratio, mask=valid_mask)

    res: Dict[str, Any] = {
        "enl": round(enl, 2),
        "epi": round(epi, 3),
        "bias_db": round(bias_db, 3),
        "ssi": round(ssi, 3),
        "smpi": round(smpi, 3),
        "ratio_var": round(min(ratio_var, 999999.0), 3),
        "moran_i": round(moran_i, 4),
        "valid_frac": round(float(np.mean(valid_mask)), 4),
        "time_ms": 0.0,
    }

    # 1.6. PSNR и SSIM (вычисляются только при наличии внешнего эталона gt_lin)
    if gt_lin is not None and gt_lin.shape == filt_lin.shape:
        gt_mask = valid_mask & build_valid_sar_mask(gt_lin)
        gt_c = np.maximum(np.asarray(gt_lin, dtype=np.float64), 1e-8)
        gt_v = gt_c[gt_mask]
        filt_gt_v = filt_c[gt_mask]
        max_val = float(np.percentile(gt_v, 99.5))
        mse = float(np.mean((gt_v - filt_gt_v) ** 2))
        psnr = float(10.0 * np.log10((max_val ** 2) / max(mse, 1e-12)))

        mu_x = float(np.mean(gt_v))
        mu_y = float(np.mean(filt_gt_v))
        var_x = float(np.var(gt_v))
        var_y = float(np.var(filt_gt_v))
        cov_xy = float(np.mean((gt_v - mu_x) * (filt_gt_v - mu_y)))

        c_ssim1 = (0.01 * max_val) ** 2
        c_ssim2 = (0.03 * max_val) ** 2
        ssim = float(((2 * mu_x * mu_y + c_ssim1) * (2 * cov_xy + c_ssim2)) /
                     ((mu_x ** 2 + mu_y ** 2 + c_ssim1) * (var_x + var_y + c_ssim2)))

        res["psnr"] = round(psnr, 2)
        res["ssim"] = round(ssim, 3)

    # --- 2. ОБЪЕКТИВНАЯ СИСТЕМА СУДЕЙ ---
    # Оценка числа взглядов L строго на пересечении валидных пикселей пары (raw, ref2)
    pair_mask = None
    if ref2_lin is not None and ref2_lin.shape == raw_c.shape:
        ref2_arr = np.asarray(ref2_lin, dtype=np.float64)
        ref2_c = np.maximum(np.where(np.isfinite(ref2_arr), ref2_arr, 1e-8), 1e-8)
        pair_mask = valid_mask & build_valid_sar_mask(ref2_arr)
        diff_ln = (np.log(raw_c) - np.log(ref2_c))[pair_mask]
        iqr = float(np.percentile(diff_ln, 75) - np.percentile(diff_ln, 25))
        sigma_diff = iqr / 1.34896
        l_est = estimate_looks_from_var((sigma_diff ** 2) / 2.0)
    else:
        # Оценка по лог-дисперсии самого однородного валидного патча сырого снимка
        p_raw = raw_c[r0:r1, c0:c1][m_patch] if np.any(m_patch) else raw_c[r0:r1, c0:c1]
        v_log_raw = float(np.var(np.log(p_raw)))
        l_est = estimate_looks_from_var(v_log_raw) if v_log_raw > 0.02 else looks

    l_est = max(0.8, min(l_est, 30.0))
    res["looks_est"] = round(l_est, 2)

    # Судья 1: Невязка и изотропная автокорреляция остатка на валидной маске
    mean_r = float(np.mean(ratio_v))
    j1_bias_db = float(10.0 * np.log10(max(mean_r, 1e-10)))
    log_r_v = np.log(np.maximum(ratio_v, 1e-8))
    j1_var_ln_r = float(np.var(log_r_v))
    psi1_target = trigamma(l_est)

    # Изотропная автокорреляция остатка на сдвиге 1 px (строки + столбцы)
    rho_r = compute_autocorr_lag1(ratio, mask=valid_mask)
    # Опорная автокорреляция спекла Sentinel-1 IW GRD (паспортная: ~0.38)
    rho_s = 0.38
    j1_d_rho = float(rho_r - rho_s)

    # Непрерывный скор [0..1] для объективного сравнения даже при пограничных срабатываниях
    j1_score = compute_judge1_score(j1_bias_db, j1_var_ln_r, psi1_target, j1_d_rho, ratio_var, mean_r)

    # Диагностика и категориальный статус Судьи 1:
    if j1_var_ln_r < 0.10 * psi1_target:
        j1_status = "IDENTITY_DEGEN"   # Фильтр выродился в тождество f(x) = x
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

    res["judge1_score"] = round(j1_score, 4)
    res["judge1_bias_db"] = round(j1_bias_db, 3)
    res["judge1_var_ln_r"] = round(j1_var_ln_r, 4)
    res["judge1_psi1_target"] = round(psi1_target, 4)
    res["judge1_d_rho"] = round(j1_d_rho, 4)
    res["judge1_status"] = j1_status

    # Судья 2: Оценка истинного логарифмического риска MSE по независимой второй дате (или сдвигам)
    shift_l = digamma(l_est) - np.log(l_est)
    if ref2_lin is not None and ref2_lin.shape == raw_c.shape and pair_mask is not None:
        # MSE_ln = mean[(ln(I2) - ln(I_hat) - shift_l)^2] - psi_1(l_est) строго по валидной маске
        diff_sq = ((np.log(ref2_c) - np.log(filt_c) - shift_l) ** 2)[pair_mask]
        j2_mse_ln = float(np.mean(diff_sq) - psi1_target)
        res["judge2_mse_ln"] = round(j2_mse_ln, 4)
        res["judge2_rmse_pct"] = round(math.sqrt(max(j2_mse_ln, 0.0)) * 100.0, 2)
    else:
        # Однодатовый режим (ref2_lin is None): оцениваем filt_c против 4 диагональных соседей
        # на шаге d = 2 (или 1 при малом растре), вынесенных за радиус корреляции спекла S1 (~1.5 px).
        step = 2 if min(h, w) >= 6 else (1 if min(h, w) >= 3 else 0)
        if step == 0:
            diff_single = ((np.log(raw_c) - np.log(filt_c) - shift_l) ** 2)[valid_mask]
            j2_mse_blind = float(np.mean(diff_single) - psi1_target)
        else:
            log_raw_pad = np.pad(np.log(raw_c), step, mode="reflect")
            mask_pad = np.pad(valid_mask, step, mode="reflect")
            log_f = np.log(filt_c)
            sq_acc = []
            for dy, dx in ((-step, -step), (-step, step), (step, -step), (step, step)):
                nbr_log = log_raw_pad[step + dy : step + dy + h, step + dx : step + dx + w]
                nbr_m = valid_mask & mask_pad[step + dy : step + dy + h, step + dx : step + dx + w]
                if np.any(nbr_m):
                    sq_acc.append(((nbr_log - log_f - shift_l) ** 2)[nbr_m])
            if sq_acc:
                j2_mse_blind = float(np.mean(np.concatenate(sq_acc)) - psi1_target)
            else:
                j2_mse_blind = float(np.mean(((np.log(raw_c) - log_f - shift_l) ** 2)[valid_mask]) - psi1_target)
        res["judge2_mse_ln"] = round(j2_mse_blind, 4)
        res["judge2_rmse_pct"] = round(math.sqrt(max(j2_mse_blind, 0.0)) * 100.0, 2)

    # --- 3. ОПЦИОНАЛЬНАЯ ПРОВЕРКА КРОСС-ПОЛЯРИЗАЦИОННОГО КАНАЛА VH ---
    if raw_vh is not None and filt_vh is not None and raw_vh.shape == filt_vh.shape:
        vh_r = np.asarray(raw_vh, dtype=np.float64)
        vh_f = np.asarray(filt_vh, dtype=np.float64)
        vh_mask = build_valid_sar_mask(vh_r)
        vh_rc = np.maximum(np.where(np.isfinite(vh_r), vh_r, 1e-8), 1e-8)
        vh_fc = np.maximum(np.where(np.isfinite(vh_f), vh_f, 1e-8), 1e-8)

        vh_ratio = vh_rc / vh_fc
        vh_ratio_v = vh_ratio[vh_mask]
        vh_mean_r = float(np.mean(vh_ratio_v))
        vh_r_var = float(np.var(vh_ratio_v))
        vh_bias_db = float(10.0 * np.log10(max(float(np.mean(vh_fc[vh_mask])), 1e-10) / max(float(np.mean(vh_rc[vh_mask])), 1e-10)))
        vh_j1_bias_db = float(10.0 * np.log10(max(vh_mean_r, 1e-10)))
        vh_j1_var_ln = float(np.var(np.log(np.maximum(vh_ratio_v, 1e-8))))
        vh_l_est = l_est
        if ref2_vh is not None and ref2_vh.shape == vh_rc.shape:
            vh_ref2_arr = np.asarray(ref2_vh, dtype=np.float64)
            vh_pair = vh_mask & build_valid_sar_mask(vh_ref2_arr)
            vh_ref2_c = np.maximum(np.where(np.isfinite(vh_ref2_arr), vh_ref2_arr, 1e-8), 1e-8)
            vh_diff = (np.log(vh_rc) - np.log(vh_ref2_c))[vh_pair]
            vh_iqr = float(np.percentile(vh_diff, 75) - np.percentile(vh_diff, 25))
            vh_l_est = max(0.8, min(estimate_looks_from_var(((vh_iqr / 1.34896) ** 2) / 2.0), 30.0))
        vh_psi1 = trigamma(vh_l_est)
        vh_d_rho = float(compute_autocorr_lag1(vh_ratio, mask=vh_mask) - rho_s)
        vh_score = compute_judge1_score(vh_j1_bias_db, vh_j1_var_ln, vh_psi1, vh_d_rho, vh_r_var, vh_mean_r)
        if vh_j1_var_ln < 0.10 * vh_psi1:
            vh_status = "IDENTITY_DEGEN"
        elif vh_r_var > 100.0 or vh_mean_r > 5.0 or np.isnan(vh_r_var):
            vh_status = "RATIO_EXPLODE"
        elif abs(vh_j1_bias_db) > 0.50:
            vh_status = "BIAS_FAIL"
        elif vh_d_rho < -0.15:
            vh_status = "UNDER_SMOOTH"
        elif vh_d_rho > +0.10:
            vh_status = "OVER_SMOOTH"
        else:
            vh_status = "PASS"

        res["vh_judge1_score"] = round(vh_score, 4)
        res["vh_judge1_status"] = vh_status
        res["vh_bias_db"] = round(vh_bias_db, 3)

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
