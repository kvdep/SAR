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


def _exact_log_gamma_diff_iqr(looks: float) -> float:
    """Точный межквартильный размах (IQR) для D = ln(n_1) - ln(n_2), где n_1, n_2 ~ i.i.d. Gamma(L, 1/L).

    Так как B = n_1 / (n_1 + n_2) ~ Beta(L, L) и n_1 / n_2 = B / (1 - B), то по симметрии
    q_{0.75}(D) = -q_{0.25}(D) = ln(b_{0.75} / (1 - b_{0.75})), откуда IQR(L) = 2 * q_{0.75}(D).
    """
    b75 = float(special.betaincinv(looks, looks, 0.75))
    b75 = min(max(b75, 0.5 + 1e-12), 1.0 - 1e-12)
    return float(2.0 * math.log(b75 / (1.0 - b75)))


def estimate_looks_from_log_diff_iqr(iqr: float) -> float:
    """Точное обращение IQR(ln(I_1 / I_2)) -> L для двух независимых Gamma(L, 1/L) дат (без гауссовой ошибки 1.34896)."""
    if not math.isfinite(iqr) or iqr <= 1e-9:
        return 50.0
    low, high = 0.5, 50.0
    if iqr >= _exact_log_gamma_diff_iqr(low):
        return low
    if iqr <= _exact_log_gamma_diff_iqr(high):
        return high
    for _ in range(40):
        mid = 0.5 * (low + high)
        if _exact_log_gamma_diff_iqr(mid) > iqr:
            low = mid
        else:
            high = mid
    return float(0.5 * (low + high))


SAR_NODATA_EPS = 1e-5  # Порог отсечения nodata-заполнения Sentinel-1 (в seasons_*.npz пустые области заполнены <= 1e-5)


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


_HOMOG_PATCH_CACHE: Dict[Tuple[Any, ...], Tuple[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]] = {}


def _array_fingerprint(arr: np.ndarray, valid_mask: np.ndarray) -> Tuple[Any, ...]:
    """Быстрый отпечаток массива для кэширования однородных патчей и оценки rho_s одной сцены."""
    h, w = arr.shape
    step_y = max(1, h // 16)
    step_x = max(1, w // 16)
    sample = arr[::step_y, ::step_x]
    return (
        h,
        w,
        int(np.count_nonzero(valid_mask)),
        round(float(np.sum(sample)), 6),
        round(float(np.sum(sample * sample)), 6),
        round(float(arr[0, 0]), 6),
        round(float(arr[-1, -1]), 6),
    )


def _find_top_homogeneous_patches(
    raw_c: np.ndarray,
    valid_mask: np.ndarray,
    top_k: int = 8,
) -> Tuple[Tuple[int, int, int, int], List[Tuple[int, int, int, int]]]:
    """Векторизованно (через 2D интегральные суммы) находит самый однородный и top-K валидных патчей.

    Ускорение ~50x по сравнению с Python-циклом по 13 879 патчам (208 ms -> <4 ms).
    Возвращает: (best_bounds, top_k_bounds).
    """
    h, w = raw_c.shape
    if h < 8 or w < 8:
        b = (0, h, 0, w)
        return b, [b]

    fp = _array_fingerprint(raw_c, valid_mask)
    cached = _HOMOG_PATCH_CACHE.get(fp)
    if cached is not None:
        return cached

    ps = min(32, max(8, h // 4), max(8, w // 4))
    stride = max(4, ps // 4)

    log_raw = np.log(np.maximum(raw_c, 1e-8))
    m_f = valid_mask.astype(np.float64)
    # Центрируем логарифм до возведения в квадрат для исключения потери точности float64
    mu0 = float(np.mean(log_raw[valid_mask])) if np.any(valid_mask) else 0.0
    z = np.where(valid_mask, log_raw - mu0, 0.0)
    z2 = z * z

    def _box_sum(a: np.ndarray) -> np.ndarray:
        integ = np.pad(a, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
        integ = np.cumsum(np.cumsum(integ, axis=0), axis=1)
        return (
            integ[ps:, ps:]
            - integ[:-ps, ps:]
            - integ[ps:, :-ps]
            + integ[:-ps, :-ps]
        )

    cnt_grid = _box_sum(m_f)[::stride, ::stride]
    sum_grid = _box_sum(z)[::stride, ::stride]
    sq_grid = _box_sum(z2)[::stride, ::stride]

    min_cnt = 0.98 * float(ps * ps)
    ok = cnt_grid >= min_cnt
    if np.any(ok):
        safe_cnt = np.maximum(cnt_grid, 1.0)
        mean_g = sum_grid / safe_cnt
        var_g = np.maximum(sq_grid / safe_cnt - mean_g * mean_g, 0.0)
        var_g = np.where(ok & np.isfinite(var_g), var_g, np.inf)
        flat_vars = var_g.ravel()
        valid_idx = np.flatnonzero(np.isfinite(flat_vars))
        order = valid_idx[np.argsort(flat_vars[valid_idx])]
        ny, nx = var_g.shape
        selected: List[Tuple[int, int, int, int]] = []
        # Берём неперекрывающиеся (или слабо перекрывающиеся) top-K патчей для устойчивой оценки rho_s
        for flat_i in order:
            iy, ix = divmod(int(flat_i), nx)
            y0, x0 = iy * stride, ix * stride
            cand = (y0, y0 + ps, x0, x0 + ps)
            if not selected:
                selected.append(cand)
            else:
                # Проверяем, что центры разнесены минимум на ps // 2
                if all(abs(y0 - py0) >= ps // 2 or abs(x0 - px0) >= ps // 2 for py0, _, px0, _ in selected):
                    selected.append(cand)
            if len(selected) >= top_k:
                break
        best_bounds = selected[0]
        result = (best_bounds, selected)
    else:
        fb = (int(h * 0.35), max(int(h * 0.35) + 1, int(h * 0.65)), int(w * 0.35), max(int(w * 0.35) + 1, int(w * 0.65)))
        result = (fb, [fb])

    if len(_HOMOG_PATCH_CACHE) >= 64:
        _HOMOG_PATCH_CACHE.clear()
    _HOMOG_PATCH_CACHE[fp] = result
    return result


def _find_homogeneous_patch_bounds(raw_c: np.ndarray, valid_mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Выбирает самый однородный валидный квадрат на сыром растре по минимуму дисперсии ln(I_raw)."""
    best_bounds, _ = _find_top_homogeneous_patches(raw_c, valid_mask, top_k=8)
    return best_bounds


def estimate_speckle_rho_s(
    raw_c: np.ndarray,
    valid_mask: np.ndarray,
    ref2_c: Optional[np.ndarray] = None,
    pair_mask: Optional[np.ndarray] = None,
    top_patches: Optional[List[Tuple[int, int, int, int]]] = None,
) -> float:
    """Эмпирически оценивает истинную автокорреляцию спекла lag-1 (rho_s) данной сцены.

    Почему нельзя фиксировать rho_s = 0.38:
    - На реальных снимках Sentinel-1 RTC фактическая lag-1 автокорреляция спекла на однородных
      участках составляет 0.61–0.74 (из-за ресэмплинга 10 м + RTC). При пороге 0.38 + 0.10 = 0.48
      даже идеальный оракул проваливается как OVER_SMOOTH на всех 8 реальных сценах.
    - На синтетическом некоррелированном Gamma-спекле истинная rho_s = 0.00; при 0.38 идеальный
      оракул проваливается как UNDER_SMOOTH.
    - И текстура сцены в raw, и сезонное изменение в ln(raw/ref2) могут смещать lag-1 корреляцию
      только ВВЕРХ (положительная пространственная корреляция объектов). Поэтому минимум между
      медианой по однородным патчам raw и оценкой по разности двух дат ln(raw/ref2) отсекает оба смещения.
    """
    if top_patches is None:
        _, top_patches = _find_top_homogeneous_patches(raw_c, valid_mask, top_k=8)

    raw_rhos: List[float] = []
    for y0, y1, x0, x1 in top_patches:
        m_sub = valid_mask[y0:y1, x0:x1]
        if int(np.count_nonzero(m_sub)) >= 16:
            r_val = compute_autocorr_lag1(raw_c[y0:y1, x0:x1], mask=m_sub)
            if math.isfinite(r_val):
                raw_rhos.append(r_val)
    rho_raw = float(np.median(raw_rhos)) if raw_rhos else 0.38

    rho_est = rho_raw
    if ref2_c is not None and pair_mask is not None and int(np.count_nonzero(pair_mask)) >= 64:
        diff_ln = np.where(pair_mask, np.log(raw_c) - np.log(ref2_c), 0.0)
        # Оцениваем lag-1 автокорреляцию разности логарифмов на самых однородных патчах (статичная местность сокращается)
        diff_rhos: List[float] = []
        for y0, y1, x0, x1 in top_patches:
            pm_sub = pair_mask[y0:y1, x0:x1]
            if int(np.count_nonzero(pm_sub)) >= 16:
                d_val = compute_autocorr_lag1(diff_ln[y0:y1, x0:x1], mask=pm_sub)
                if math.isfinite(d_val):
                    diff_rhos.append(d_val)
        if diff_rhos:
            rho_diff = float(np.median(diff_rhos))
            rho_est = min(rho_raw, rho_diff)

    return float(max(0.0, min(rho_est, 0.85)))


def _compute_windowed_ssim(
    gt_c: np.ndarray,
    filt_c: np.ndarray,
    gt_mask: np.ndarray,
    data_range: float,
) -> float:
    """Оконный 11x11 гауссов SSIM (Wang et al., IEEE TIP 2004, sigma=1.5) на валидной маске."""
    h, w = gt_c.shape
    c1 = (0.01 * max(data_range, 1e-8)) ** 2
    c2 = (0.03 * max(data_range, 1e-8)) ** 2
    if min(h, w) < 7:
        gv = gt_c[gt_mask]
        fv = filt_c[gt_mask]
        mu_x, mu_y = float(np.mean(gv)), float(np.mean(fv))
        var_x, var_y = float(np.var(gv)), float(np.var(fv))
        cov_xy = float(np.mean((gv - mu_x) * (fv - mu_y)))
        return float(((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) /
                     ((mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)))

    sigma = 1.5
    truncate = 3.5  # 2 * round(1.5 * 3.5) + 1 = 11 px
    # Нормализованная гауссова свертка по маске, чтобы nodata-края не загрязняли SSIM
    w_mask = gt_mask.astype(np.float64)
    w_sum = np.maximum(ndimage.gaussian_filter(w_mask, sigma=sigma, truncate=truncate, mode="reflect"), 1e-12)
    x = np.where(gt_mask, gt_c, 0.0)
    y = np.where(gt_mask, filt_c, 0.0)

    mu_x = ndimage.gaussian_filter(x, sigma=sigma, truncate=truncate, mode="reflect") / w_sum
    mu_y = ndimage.gaussian_filter(y, sigma=sigma, truncate=truncate, mode="reflect") / w_sum
    mu_xx = ndimage.gaussian_filter(x * x, sigma=sigma, truncate=truncate, mode="reflect") / w_sum
    mu_yy = ndimage.gaussian_filter(y * y, sigma=sigma, truncate=truncate, mode="reflect") / w_sum
    mu_xy = ndimage.gaussian_filter(x * y, sigma=sigma, truncate=truncate, mode="reflect") / w_sum

    var_x = np.maximum(mu_xx - mu_x * mu_x, 0.0)
    var_y = np.maximum(mu_yy - mu_y * mu_y, 0.0)
    cov_xy = mu_xy - mu_x * mu_y

    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    )
    return float(np.mean(ssim_map[gt_mask]))


def _classify_judge1_status(
    invalid_out_frac: float,
    ratio_var: float,
    mean_r: float,
    j1_var_ln_r: float,
    psi1_target: float,
    j1_bias_db: float,
    j1_d_rho: float,
) -> str:
    """Классификатор статуса Судьи 1 со строгим приоритетом критических аварий до проверки тождества."""
    if invalid_out_frac > 0.05 or not (math.isfinite(ratio_var) and math.isfinite(mean_r) and math.isfinite(j1_var_ln_r)):
        return "NAN_OUTPUT"
    if ratio_var > 100.0 or mean_r > 5.0 or j1_var_ln_r > 5.0 * max(psi1_target, 1e-6):
        return "RATIO_EXPLODE"
    if abs(j1_bias_db) > 0.50:
        return "BIAS_FAIL"
    if j1_var_ln_r < 0.10 * psi1_target:
        return "IDENTITY_DEGEN"
    if j1_d_rho < -0.15:
        return "UNDER_SMOOTH"
    if j1_d_rho > +0.10 or j1_var_ln_r > 2.0 * max(psi1_target, 1e-6):
        return "OVER_SMOOTH"
    return "PASS"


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
    rho_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Вычисляет полный вектор показателей фильтрации радиолокационных изображений (VV и опционально VH).

    Ключевые инварианты (редакция 2026-12-20 после полного аудита):
    1. Исключение nodata-заполнения (<= 1e-5) через build_valid_sar_mask; невалидные выходы фильтра
       (NaN/Inf/<=0 > 5% валидных пикселей) диагностируются статусом NAN_OUTPUT (score=0.0).
    2. Оценка ENL проводится на самом однородном валидном квадрате сырого растра (векторизованный поиск).
    3. Оценка числа взглядов L по паре дат использует точный межквартильный размах разности лог-Гамма
       величин через Beta(L, L) (без гауссовой аппроксимации 1.34896).
    4. Опорная автокорреляция спекла rho_s оценивается эмпирически по однородным патчам данной сцены
       (и при наличии ref2 — с отсечением статической текстуры через ln(raw/ref2)), либо задаётся явно.
    5. SSIM вычисляется оконным 11x11 гауссовым методом Wang et al. (2004); SMPI масштабно-инвариантен.
    6. При передаче пары (raw_vh, filt_vh) и опционально ref2_vh вычисляются и Судья 1, и честный Судья 2
       для канала VH (`vh_judge2_mse_ln`, `vh_judge2_rmse_pct`).
    """
    raw_arr = np.asarray(raw_lin, dtype=np.float64)
    filt_arr = np.asarray(filt_lin, dtype=np.float64)
    valid_mask = build_valid_sar_mask(raw_arr)
    n_valid = int(np.count_nonzero(valid_mask))
    if n_valid == 0:
        valid_mask = np.ones(raw_arr.shape, dtype=bool)
        n_valid = int(valid_mask.size)

    bad_filt_on_valid = valid_mask & (~np.isfinite(filt_arr) | (filt_arr <= 0.0))
    invalid_out_frac = float(np.count_nonzero(bad_filt_on_valid)) / float(max(n_valid, 1))

    raw_c = np.maximum(np.where(np.isfinite(raw_arr), raw_arr, 1e-8), 1e-8)
    filt_c = np.maximum(np.where(np.isfinite(filt_arr), filt_arr, 1e-8), 1e-8)
    h, w = raw_c.shape

    # --- 1. КЛАССИЧЕСКИЕ МЕТРИКИ ---
    (r0, r1, c0, c1), top_patches = _find_top_homogeneous_patches(raw_c, valid_mask, top_k=8)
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

    # 1.4. SSI и масштабно-инвариантный SMPI (Shamsoddini & Trinder 2010) на валидной маске
    std_raw = float(np.std(raw_v))
    std_filt = float(np.std(filt_v))
    ssi = float((std_filt / max(mean_filt, 1e-10)) / max(std_raw / max(mean_raw, 1e-10), 1e-10))
    q_smpi = 1.0 + abs(mean_raw - mean_filt) / max(mean_raw, 1e-10)
    smpi = float(q_smpi * std_filt / max(std_raw, 1e-10))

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
        "invalid_out_frac": round(invalid_out_frac, 4),
        "time_ms": 0.0,
    }

    # 1.6. PSNR и оконный SSIM (вычисляются только при наличии внешнего эталона gt_lin)
    if gt_lin is not None and gt_lin.shape == filt_lin.shape:
        gt_mask = valid_mask & build_valid_sar_mask(gt_lin)
        if int(np.count_nonzero(gt_mask)) >= 4:
            gt_c = np.maximum(np.asarray(gt_lin, dtype=np.float64), 1e-8)
            gt_v = gt_c[gt_mask]
            filt_gt_v = filt_c[gt_mask]
            max_val = float(np.percentile(gt_v, 99.5))
            mse = float(np.mean((gt_v - filt_gt_v) ** 2))
            psnr = float(10.0 * np.log10((max(max_val, 1e-8) ** 2) / max(mse, 1e-12)))
            ssim = _compute_windowed_ssim(gt_c, filt_c, gt_mask, data_range=max_val)
            res["psnr"] = round(psnr, 2)
            res["ssim"] = round(ssim, 3)

    # --- 2. ОБЪЕКТИВНАЯ СИСТЕМА СУДЕЙ ---
    pair_mask = None
    ref2_c = None
    has_valid_pair = False
    if ref2_lin is not None and ref2_lin.shape == raw_c.shape:
        ref2_arr = np.asarray(ref2_lin, dtype=np.float64)
        ref2_c = np.maximum(np.where(np.isfinite(ref2_arr), ref2_arr, 1e-8), 1e-8)
        pair_mask = valid_mask & build_valid_sar_mask(ref2_arr)
        pair_cnt = int(np.count_nonzero(pair_mask))
        res["pair_valid_frac"] = round(float(pair_cnt) / float(max(raw_c.size, 1)), 4)
        if pair_cnt >= 16:
            has_valid_pair = True
            diff_ln = (np.log(raw_c) - np.log(ref2_c))[pair_mask]
            iqr = float(np.percentile(diff_ln, 75) - np.percentile(diff_ln, 25))
            l_est = estimate_looks_from_log_diff_iqr(iqr)
        else:
            p_raw = raw_c[r0:r1, c0:c1][m_patch] if np.any(m_patch) else raw_c[r0:r1, c0:c1]
            v_log_raw = float(np.var(np.log(p_raw)))
            l_est = estimate_looks_from_var(v_log_raw) if v_log_raw > 0.02 else looks
    else:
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

    rho_r = compute_autocorr_lag1(ratio, mask=valid_mask)
    rho_s_target = (
        float(rho_s)
        if rho_s is not None
        else estimate_speckle_rho_s(
            raw_c,
            valid_mask,
            ref2_c=ref2_c if has_valid_pair else None,
            pair_mask=pair_mask if has_valid_pair else None,
            top_patches=top_patches,
        )
    )
    j1_d_rho = float(rho_r - rho_s_target)

    j1_status = _classify_judge1_status(
        invalid_out_frac=invalid_out_frac,
        ratio_var=ratio_var,
        mean_r=mean_r,
        j1_var_ln_r=j1_var_ln_r,
        psi1_target=psi1_target,
        j1_bias_db=j1_bias_db,
        j1_d_rho=j1_d_rho,
    )
    j1_score = (
        0.0
        if j1_status == "NAN_OUTPUT"
        else compute_judge1_score(j1_bias_db, j1_var_ln_r, psi1_target, j1_d_rho, ratio_var, mean_r)
    )

    res["judge1_score"] = round(j1_score, 4)
    res["judge1_bias_db"] = round(j1_bias_db, 3)
    res["judge1_var_ln_r"] = round(j1_var_ln_r, 4)
    res["judge1_psi1_target"] = round(psi1_target, 4)
    res["judge1_rho_s_target"] = round(rho_s_target, 4)
    res["judge1_d_rho"] = round(j1_d_rho, 4)
    res["judge1_status"] = j1_status

    # Судья 2: Несмещённый логарифмический риск MSE по независимой второй дате (или сдвигам)
    shift_l = digamma(l_est) - np.log(l_est)
    if has_valid_pair and ref2_c is not None and pair_mask is not None:
        diff_sq = ((np.log(ref2_c) - np.log(filt_c) - shift_l) ** 2)[pair_mask]
        j2_mse_ln = float(np.mean(diff_sq) - psi1_target)
        res["judge2_mse_ln"] = round(j2_mse_ln, 4)
        res["judge2_rmse_pct"] = round(math.sqrt(max(j2_mse_ln, 0.0)) * 100.0, 2)
    else:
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

    # --- 3. ОПЦИОНАЛЬНАЯ ПРОВЕРКА КРОСС-ПОЛЯРИЗАЦИОННОГО КАНАЛА VH (СУДЬЯ 1 + СУДЬЯ 2) ---
    if raw_vh is not None and filt_vh is not None and raw_vh.shape == filt_vh.shape:
        vh_r = np.asarray(raw_vh, dtype=np.float64)
        vh_f = np.asarray(filt_vh, dtype=np.float64)
        vh_mask = build_valid_sar_mask(vh_r)
        vh_n_valid = int(np.count_nonzero(vh_mask))
        if vh_n_valid == 0:
            vh_mask = np.ones(vh_r.shape, dtype=bool)
            vh_n_valid = int(vh_mask.size)
        vh_bad_f = vh_mask & (~np.isfinite(vh_f) | (vh_f <= 0.0))
        vh_invalid_out_frac = float(np.count_nonzero(vh_bad_f)) / float(max(vh_n_valid, 1))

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
        vh_has_pair = False
        vh_pair = None
        vh_ref2_c = None
        if ref2_vh is not None and ref2_vh.shape == vh_rc.shape:
            vh_ref2_arr = np.asarray(ref2_vh, dtype=np.float64)
            vh_pair = vh_mask & build_valid_sar_mask(vh_ref2_arr)
            if int(np.count_nonzero(vh_pair)) >= 16:
                vh_has_pair = True
                vh_ref2_c = np.maximum(np.where(np.isfinite(vh_ref2_arr), vh_ref2_arr, 1e-8), 1e-8)
                vh_diff = (np.log(vh_rc) - np.log(vh_ref2_c))[vh_pair]
                vh_iqr = float(np.percentile(vh_diff, 75) - np.percentile(vh_diff, 25))
                vh_l_est = max(0.8, min(estimate_looks_from_log_diff_iqr(vh_iqr), 30.0))

        vh_psi1 = trigamma(vh_l_est)
        vh_rho_s = (
            float(rho_s)
            if rho_s is not None
            else estimate_speckle_rho_s(
                vh_rc,
                vh_mask,
                ref2_c=vh_ref2_c if vh_has_pair else None,
                pair_mask=vh_pair if vh_has_pair else None,
            )
        )
        vh_d_rho = float(compute_autocorr_lag1(vh_ratio, mask=vh_mask) - vh_rho_s)
        vh_status = _classify_judge1_status(
            invalid_out_frac=vh_invalid_out_frac,
            ratio_var=vh_r_var,
            mean_r=vh_mean_r,
            j1_var_ln_r=vh_j1_var_ln,
            psi1_target=vh_psi1,
            j1_bias_db=vh_j1_bias_db,
            j1_d_rho=vh_d_rho,
        )
        vh_score = (
            0.0
            if vh_status == "NAN_OUTPUT"
            else compute_judge1_score(vh_j1_bias_db, vh_j1_var_ln, vh_psi1, vh_d_rho, vh_r_var, vh_mean_r)
        )

        # Судья 2 по каналу VH
        vh_shift_l = digamma(vh_l_est) - np.log(vh_l_est)
        if vh_has_pair and vh_ref2_c is not None and vh_pair is not None:
            vh_diff_sq = ((np.log(vh_ref2_c) - np.log(vh_fc) - vh_shift_l) ** 2)[vh_pair]
            vh_j2_mse = float(np.mean(vh_diff_sq) - vh_psi1)
        else:
            vh_h, vh_w = vh_rc.shape
            step = 2 if min(vh_h, vh_w) >= 6 else (1 if min(vh_h, vh_w) >= 3 else 0)
            if step == 0:
                vh_j2_mse = float(np.mean(((np.log(vh_rc) - np.log(vh_fc) - vh_shift_l) ** 2)[vh_mask]) - vh_psi1)
            else:
                log_vh_pad = np.pad(np.log(vh_rc), step, mode="reflect")
                vh_m_pad = np.pad(vh_mask, step, mode="reflect")
                log_vh_f = np.log(vh_fc)
                sq_vh = []
                for dy, dx in ((-step, -step), (-step, step), (step, -step), (step, step)):
                    nbr_l = log_vh_pad[step + dy : step + dy + vh_h, step + dx : step + dx + vh_w]
                    nbr_m = vh_mask & vh_m_pad[step + dy : step + dy + vh_h, step + dx : step + dx + vh_w]
                    if np.any(nbr_m):
                        sq_vh.append(((nbr_l - log_vh_f - vh_shift_l) ** 2)[nbr_m])
                vh_j2_mse = (
                    float(np.mean(np.concatenate(sq_vh)) - vh_psi1)
                    if sq_vh
                    else float(np.mean(((np.log(vh_rc) - log_vh_f - vh_shift_l) ** 2)[vh_mask]) - vh_psi1)
                )

        res["vh_judge1_score"] = round(vh_score, 4)
        res["vh_judge1_status"] = vh_status
        res["vh_bias_db"] = round(vh_bias_db, 3)
        res["vh_judge2_mse_ln"] = round(vh_j2_mse, 4)
        res["vh_judge2_rmse_pct"] = round(math.sqrt(max(vh_j2_mse, 0.0)) * 100.0, 2)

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
    safe_arr = np.nan_to_num(arr, nan=vmin, posinf=vmax, neginf=vmin)
    norm = np.clip((safe_arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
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
    n_runs: int = 3,
    **kwargs: Any,
) -> float:
    """Измеряет медианное время выполнения алгоритма в миллисекундах (с синхронизацией CUDA)."""
    use_cuda = torch.cuda.is_available()
    # Прогревочный прогон (исключения не подавляются молча)
    spec.execute(vv, vh, **kwargs)
    if use_cuda:
        torch.cuda.synchronize()

    times = []
    for _ in range(max(1, n_runs)):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        spec.execute(vv, vh, **kwargs)
        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return round(float(np.median(times)), 2)
