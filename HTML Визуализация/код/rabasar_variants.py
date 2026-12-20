# -*- coding: utf-8 -*-
"""Модульная реализация обобщённого семейства RABASAR для абляций и продакшен-инференса.

Реализованные оси пространства RABASAR:
1. Конструкция суперизображения (`super_mode`):
   - `am`: равновесное арифметическое среднее валидных дат (включая целевую w_t), O(1) по RAM;
   - `loo`: Leave-One-Out (среднее по всем датам k != t; убирает корреляцию спекла числителя и знаменателя);
   - `bwam_glr`: бинарно/мягко взвешенное среднее с патчевым GLR-тестом изменений (Zhao et al. 2019, Sec. III-C);
   - `bwam_joint`: совместный кросс-поляризационный GLR-тест по VV + VH одновременно;
   - `median`: попиксельная медиана по валидным датам (устойчива к сдвигам орбит и сезонным выбросам).
2. Пространственная обработка суперизображения (`blend_super`, `super_denoiser`):
   - Тайлированный SD-Nagao (исключает VRAM OOM на растрах > 20 МП) или без сглаживания (`blend_super=0`).
3. Денойзер отношения (`ratio_denoiser`):
   - `rpn_trigamma`: стандартная сеть SAR_RPN_ConvNeXt (поддержка произвольного пути весов);
   - `ratio_rpn_v2`: новая сеть SAR_Ratio_RPN_ConvNeXt с кондиционированием на sigma_tgt(L, M);
   - `sd_nagao`: стохастические расстояния Нагао-Мацуямы с откалиброванным L_ratio;
   - `tau_p`: фильтр Польцеля-Спокойного с откалиброванным L_ratio;
   - `bilateral`: краесохраняющий билатеральный фильтр в лог-пространстве отношения;
   - `rulog_admm`: оригинальный RuLoG ADMM (Zhao et al. 2019, Alg. 1) с точным z-Fisher правдоподобием и шагами Ньютона;
   - `log_guided`: краесохраняющий Guided Filter (He et al. 2013) в лог-пространстве отношения с eps = eps_mult * sigma_tgt^2;
   - `log_nlm`: нелокальное среднее (OpenCV fastNlMeansDenoising) в лог-пространстве отношения с калибровкой h по sigma_tgt;
   - `log_wavelet_bayes`: 2D DWT BayesShrink (pywt) в лог-пространстве отношения с точной sigma_tgt;
   - произвольный односнимочный фильтр из FilterRegistry (`<filter_id>` или `registry:<filter_id>`) с автокалибровкой `looks = l_ratio_eff`.
4. Откат при M = 1 (`single_date_fallback`):
   - Вместо возврата сырого снимка при отсутствии архива применяет односнимочный SD-Nagao.
"""

from __future__ import annotations

import inspect
import math
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import pywt
from scipy import ndimage, special
import torch
import torch.nn as nn

try:
    from .config import WEIGHTS_DIR
    from .filter_registry import FilterRegistry, estimate_looks_from_var
    from .filters_literature_315 import (
        _apply_sd_nagao_1ch,
        _run_scale_equivariant_dl_tiled,
    )
    from .filters_suite import device as suite_device, _dl_tile_starts
    from .models import SAR_NAFNet, SAR_RPN_ConvNeXt, SAR_Ratio_RPN_ConvNeXt
    from .rabasar_extra_denoisers import EXTRA_DENOISER_NAMES, log_nlm_gpu_1ch, log_tv_chambolle_1ch, run_extra_ratio_denoiser_1ch
except ImportError:
    from config import WEIGHTS_DIR
    from filter_registry import FilterRegistry, estimate_looks_from_var
    from filters_literature_315 import (
        _apply_sd_nagao_1ch,
        _run_scale_equivariant_dl_tiled,
    )
    from filters_suite import device as suite_device, _dl_tile_starts
    from models import SAR_NAFNet, SAR_RPN_ConvNeXt, SAR_Ratio_RPN_ConvNeXt
    from rabasar_extra_denoisers import EXTRA_DENOISER_NAMES, log_nlm_gpu_1ch, log_tv_chambolle_1ch, run_extra_ratio_denoiser_1ch


_MODEL_CACHE: Dict[Tuple[str, str], nn.Module] = {}


def clear_variant_model_cache() -> None:
    _MODEL_CACHE.clear()


def load_rpn_model(weights_path: str, arch: str = "rpn_trigamma", target_device: Optional[torch.device] = None) -> nn.Module:
    """Загружает и кэширует веса SAR_RPN_ConvNeXt, SAR_Ratio_RPN_ConvNeXt или SAR_NAFNet (GR2R)."""
    dev = target_device or suite_device
    key = (os.path.abspath(weights_path), f"{arch}:{dev}")
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if arch == "ratio_rpn_v2":
        model: nn.Module = SAR_Ratio_RPN_ConvNeXt(dim=64, depth=3, kernel_size=5).to(dev)
    elif arch == "gr2r_nafnet":
        model = SAR_NAFNet(in_channels=1, width=24).to(dev)
    else:
        model = SAR_RPN_ConvNeXt(in_channels=1, dim=64, depth=3).to(dev)
    state = torch.load(weights_path, map_location=dev, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    _MODEL_CACHE[key] = model
    return model


def _run_gr2r_tiled(
    model: nn.Module,
    img: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    alpha_split: float = 0.25,
    mc_samples: int = 4,
    looks: float = 4.4,
    batch_size: int = 16,
    seed: int = 12345,
) -> np.ndarray:
    """Быстрый масштабно-эквивариантный GPU-инференс GR2R-NAFNet с точным looks, alpha_split до 0.50 и батчингом."""
    source = np.maximum(np.asarray(img, dtype=np.float32), 1e-8)
    height, width = source.shape
    ps = max(32, min(int(patch_size), 1024))
    ov = max(0, min(int(overlap), ps - 1))
    mc = max(1, int(mc_samples))
    alpha = float(np.clip(alpha_split, 0.0, 0.50))

    scale = max(float(np.mean(source)), 1e-6)
    norm = source / scale
    pad_h, pad_w = max(0, ps - height), max(0, ps - width)
    padded = np.pad(norm, ((0, pad_h), (0, pad_w)), mode="reflect" if min(height, width) > 1 else "edge")
    ph, pw = padded.shape

    coords = [(y, x) for y in _dl_tile_starts(ph, ps, ov) for x in _dl_tile_starts(pw, ps, ov)]
    pixel_budget = 1024 * 1024
    eff_bs = max(1, min(int(batch_size), max(1, pixel_budget // (ps * ps))))

    accum = np.zeros((ph, pw), dtype=np.float32)
    weight = np.zeros((ph, pw), dtype=np.float32)
    hann_1d = np.hanning(ps).astype(np.float32)
    hann_2d = np.outer(hann_1d, hann_1d) + np.float32(1e-4)

    dev = next(model.parameters()).device
    use_amp = (dev.type == "cuda") and (ps >= 64)
    rng = np.random.default_rng(seed)

    with torch.inference_mode():
        for start in range(0, len(coords), eff_bs):
            chunk = coords[start : start + eff_bs]
            batch_np = np.stack([np.ascontiguousarray(padded[y : y + ps, x : x + ps]) for y, x in chunk], axis=0)[:, None, :, :]
            tensor = torch.from_numpy(batch_np).to(dev)
            tile_log_var = torch.var(torch.log(torch.clamp(tensor, min=1e-6)), dim=(-2, -1), keepdim=True)
            if alpha > 0.0 and mc >= 1 and bool(torch.any(tile_log_var > 1e-6)):
                acc_mc = torch.zeros_like(tensor)
                a_p = max(float(looks) * alpha, 1e-3)
                b_p = max(float(looks) * (1.0 - alpha), 1e-3)
                for _ in range(mc):
                    omega_np = rng.beta(a_p, b_p, size=batch_np.shape).astype(np.float32)
                    omega_t = torch.from_numpy(omega_np).to(dev)
                    y1 = torch.where(
                        tile_log_var > 1e-6,
                        torch.clamp(tensor * (1.0 - omega_t) / max(1.0 - alpha, 1e-3), min=1e-6),
                        tensor,
                    )
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        acc_mc = acc_mc + model(y1).float()
                outputs = (acc_mc / float(mc)).squeeze(1).cpu().numpy()
            else:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(tensor).float().squeeze(1).cpu().numpy()
            for (y, x), out_tile in zip(chunk, outputs):
                accum[y : y + ps, x : x + ps] += out_tile * hann_2d
                weight[y : y + ps, x : x + ps] += hann_2d

    result = (accum[:height, :width] / np.maximum(weight[:height, :width], 1e-8)) * scale
    return np.maximum(result, 1e-4).astype(np.float32)


def ratio_noise_stats(looks: float, m_eff: float, super_mode: str = "am") -> Tuple[float, float, float]:
    """Точные аналитические лог-моменты (mu_ln, var_ln, L_ratio_eff) отношения tau = w_t / s.

    - Для `am` / `am_light` / `bwam_*` / `median` (целевая дата включена в s):
      tau ~ M * Beta(L, (M-1)*L) => var_ln = psi_1(L) - psi_1(M*L).
    - Для `loo` / `loo_light` (целевая дата исключена из s):
      tau ~ Fisher(1, L, (M-1)*L) => var_ln = psi_1(L) + psi_1((M-1)*L).
    """
    l0 = max(float(looks), 0.5)
    m = max(float(m_eff), 1.05)
    if super_mode in ("loo", "loo_light"):
        l_m = max(l0 * max(m - 1.0, 1.0), 0.5)
        if super_mode == "loo_light":
            l_m = l_m * 2.2  # Лёгкая предочистка кадров повышает эффективное число взглядов знаменателя
        mu_ln = float((special.digamma(l0) - math.log(l0)) - (special.digamma(l_m) - math.log(l_m)))
        var_ln = float(special.polygamma(1, l0) + special.polygamma(1, l_m))
    else:
        l_tot = max(l0 * m * (1.8 if super_mode in ("am_light", "bwam_light") else 1.0), l0 + 1e-3)
        mu_ln = float(math.log(m) + special.digamma(l0) - special.digamma(l_tot))
        var_ln = max(float(special.polygamma(1, l0) - special.polygamma(1, l_tot)), 1e-4)
    l_ratio_eff = estimate_looks_from_var(var_ln)
    return mu_ln, var_ln, l_ratio_eff


def _sd_nagao_tiled_1ch(
    img: np.ndarray,
    looks: float = 4.4,
    alpha_sig: float = 0.20,
    dist_type: str = "hellinger",
    win: int = 5,
    tile_size: int = 1024,
) -> np.ndarray:
    """Тайлированный вызов SD-Nagao с точным отражающим перекрытием pad=win//2.

    Устраняет квадратичный рост VRAM на растрах > 20 МП при побитовой эквивалентности с полным кадром.
    """
    h, w = img.shape
    if h <= tile_size and w <= tile_size:
        return _apply_sd_nagao_1ch(img, looks=looks, alpha_sig=alpha_sig, dist_type=dist_type, win=win)
    pad = max(int(win) // 2 + 1, 4)
    out = np.empty((h, w), dtype=np.float32)
    for y0 in range(0, h, tile_size):
        y1 = min(y0 + tile_size, h)
        py0, py1 = max(0, y0 - pad), min(h, y1 + pad)
        for x0 in range(0, w, tile_size):
            x1 = min(x0 + tile_size, w)
            px0, px1 = max(0, x0 - pad), min(w, x1 + pad)
            res = _apply_sd_nagao_1ch(img[py0:py1, px0:px1], looks=looks, alpha_sig=alpha_sig, dist_type=dist_type, win=win)
            out[y0:y1, x0:x1] = res[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
    return out


def _light_denoise_frame_1ch(frame: np.ndarray, looks: float = 4.4, blend_raw: float = 0.35) -> np.ndarray:
    """Лёгкое краесохраняющее обесшумливание отдельного кадра перед усреднением в суперизображение s(p).

    Сохраняет мелкие контуры (окно 5x5 SD-Nagao + мягкое подмешивание сырого кадра) и
    снижает дисперсию знаменателя и шумы GLR-весов на малом числе дат M=2..4.
    """
    valid = frame > 1e-5
    den = _sd_nagao_tiled_1ch(frame, looks=looks, alpha_sig=0.20, dist_type="hellinger", win=5)
    alpha = float(np.clip(blend_raw, 0.0, 1.0))
    out = np.where(valid, alpha * frame + (1.0 - alpha) * den, frame)
    return np.maximum(out, 1e-8).astype(np.float32)


def _select_frames(
    img_f: np.ndarray,
    stack: Sequence[np.ndarray],
    temporal_target_index: Optional[int],
    temporal_positions: Optional[list[int]],
    temporal_count: int,
) -> Tuple[list[np.ndarray], int]:
    m_total = len(stack)
    if temporal_target_index is not None:
        t_idx = max(0, min(int(temporal_target_index), m_total - 1))
    else:
        t_idx = int(np.argmin([float(np.mean((np.asarray(f, dtype=np.float64) - img_f.astype(np.float64)) ** 2)) for f in stack]))
    positions = list(range(m_total)) if (temporal_positions is None or len(temporal_positions) != m_total) else list(temporal_positions)
    t_count = int(temporal_count)
    if 0 < t_count < m_total:
        t_pos = positions[t_idx]
        others = [i for i in range(m_total) if i != t_idx]
        others.sort(key=lambda idx: (abs(positions[idx] - t_pos), positions[idx], idx))
        selected = sorted([t_idx] + others[: t_count - 1])
        new_t_idx = selected.index(t_idx)
        return [np.maximum(np.asarray(stack[i], dtype=np.float32), 1e-8) for i in selected], new_t_idx
    return [np.maximum(np.asarray(f, dtype=np.float32), 1e-8) for f in stack], t_idx


def _glr_similarity_weight(
    target_frame: np.ndarray,
    other_frame: np.ndarray,
    looks: float = 4.4,
    patch_win: int = 5,
    glr_thresh: float = 1.5,
) -> np.ndarray:
    """Патчевый GLR-тест (Zhao et al. 2019, Sec. III-C) с корректным учётом эффективного числа отсчётов N_eff.

    Для патчевых средних u_t, u_k в окне patch_win x patch_win (с поправкой на пространственную
    корреляцию RTC-спекла N_eff = max(1, patch_win^2 / 3.5)):
        d_GLR = 2 * L * N_eff * ln((u_t + u_k) / (2 * sqrt(u_t * u_k))) >= 0.
    Без множителя N_eff реальная гарь -3 дБ давала d_GLR=0.52 < 1.5 и вес w=1.000;
    с учётом N_eff чистый спекл даёт w~1.0, а гарь -3..-4 дБ подавляется до w < 0.05.
    """
    pw = max(1, int(patch_win))
    ut = np.maximum(ndimage.uniform_filter(target_frame.astype(np.float64), size=pw, mode="reflect"), 1e-8)
    uk = np.maximum(ndimage.uniform_filter(other_frame.astype(np.float64), size=pw, mode="reflect"), 1e-8)
    n_eff = max(1.0, float(pw * pw) / 3.5)
    log_ratio = np.log(0.5 * (ut + uk) / np.sqrt(ut * uk))
    d_glr = 2.0 * float(looks) * n_eff * np.maximum(log_ratio, 0.0)
    w = np.exp(-np.maximum(d_glr - float(glr_thresh), 0.0) * 1.5)
    return w.astype(np.float64)


def build_super_image(
    img_f: np.ndarray,
    frames: Sequence[np.ndarray],
    t_idx: int,
    super_mode: str = "am",
    looks: float = 4.4,
    glr_thresh: float = 1.5,
    glr_win: int = 5,
    joint_ref_frames: Optional[Tuple[np.ndarray, Sequence[np.ndarray]]] = None,
) -> Tuple[np.ndarray, float]:
    """Строит суперизображение строго по валидным отсчётам (> 1e-5) с O(1) пиковой RAM по числу дат M.

    Поддерживает режимы:
      - `am`, `loo`, `median`, `bwam_glr`, `bwam_joint`
      - `am_light`, `loo_light`, `bwam_light` (усреднение по легко обесшумленным снимкам).
    """
    h, w = img_f.shape
    target_valid = img_f > 1e-5
    m_total = len(frames)

    if super_mode == "median":
        arr = np.full((m_total, h, w), np.nan, dtype=np.float32)
        for k, fr in enumerate(frames):
            arr[k] = np.where(fr > 1e-5, fr, np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr, axis=0)
        super_img = np.where(target_valid & np.isfinite(med), med, img_f).astype(np.float32)
        valid_cnt_med = float(np.median(np.sum(np.isfinite(arr), axis=0)[target_valid])) if np.any(target_valid) else 1.0
        return np.maximum(super_img, 1e-8), max(1.0, valid_cnt_med * 0.72)

    use_light = super_mode in ("am_light", "loo_light", "bwam_light")
    target_for_glr = _light_denoise_frame_1ch(img_f, looks=looks) if super_mode == "bwam_light" else img_f
    joint_tgt_glr = None
    if super_mode == "bwam_light" and joint_ref_frames is not None:
        joint_tgt_glr = _light_denoise_frame_1ch(joint_ref_frames[0], looks=looks)

    acc_sum = np.zeros((h, w), dtype=np.float64)
    acc_w = np.zeros((h, w), dtype=np.float64)

    for k, fr in enumerate(frames):
        if super_mode in ("loo", "loo_light") and k == t_idx:
            continue
        valid_k = (fr > 1e-5).astype(np.float64)
        fr_used = _light_denoise_frame_1ch(fr, looks=looks) if use_light else fr
        if super_mode == "bwam_glr" and k != t_idx:
            wk = valid_k * _glr_similarity_weight(img_f, fr, looks=looks, patch_win=glr_win, glr_thresh=glr_thresh)
        elif super_mode == "bwam_joint" and k != t_idx and joint_ref_frames is not None:
            w_self = _glr_similarity_weight(img_f, fr, looks=looks, patch_win=glr_win, glr_thresh=glr_thresh)
            j_tgt, j_frs = joint_ref_frames
            w_other = _glr_similarity_weight(j_tgt, j_frs[k], looks=looks, patch_win=glr_win, glr_thresh=glr_thresh)
            wk = valid_k * np.minimum(w_self, w_other)
        elif super_mode == "bwam_light" and k != t_idx:
            w_self = _glr_similarity_weight(target_for_glr, fr_used, looks=looks, patch_win=glr_win, glr_thresh=glr_thresh)
            if joint_ref_frames is not None and joint_tgt_glr is not None:
                j_other_light = _light_denoise_frame_1ch(joint_ref_frames[1][k], looks=looks)
                w_other = _glr_similarity_weight(joint_tgt_glr, j_other_light, looks=looks, patch_win=glr_win, glr_thresh=glr_thresh)
                wk = valid_k * np.minimum(w_self, w_other)
            else:
                wk = valid_k * w_self
        else:
            wk = valid_k
        acc_sum += fr_used.astype(np.float64) * wk
        acc_w += wk

    has_val = target_valid & (acc_w > 1e-6)
    super_img = np.where(has_val, acc_sum / np.maximum(acc_w, 1e-6), img_f.astype(np.float64)).astype(np.float32)
    m_eff = float(np.median(acc_w[has_val])) if np.any(has_val) else 1.0
    if super_mode in ("loo", "loo_light"):
        m_eff = m_eff + 1.0
    return np.maximum(super_img, 1e-8), max(1.0, m_eff)


def _rulog_admm_1ch(
    ratio_t: np.ndarray,
    looks_num: float = 4.4,
    looks_den: float = 8.8,
    n_admm: int = 6,
    n_newton: int = 8,
    sigma_mult: float = 1.0,
) -> np.ndarray:
    """Точная реализация RuLoG (Zhao et al. 2019, Alg. 1): PnP-ADMM с правдоподобием z-Fisher.

    Минимизирует: -ln p_y(y | x; L, L_m) + R(x), где y = ln(tau_t), x = ln(rho_t),
    используя точные шаги Ньютона (Eq. 19) и краесохраняющий гауссовский денойзер (bilateral).
    """
    l1 = max(float(looks_num), 0.5)
    lm = max(float(looks_den), 0.5)
    y = np.log(np.maximum(ratio_t.astype(np.float64), 1e-6))

    # Несмещённая инициализация (Algorithm 1, строка 5)
    bias_shift = math.log(l1 / lm) + float(special.digamma(lm) - special.digamma(l1))
    x_hat = y + bias_shift
    d_dual = np.zeros_like(x_hat)
    beta = 1.0 + 2.0 / l1 + 2.0 / lm
    sigma_g = float(sigma_mult) / math.sqrt(beta)

    for _ in range(max(1, int(n_admm))):
        # Шаг 1: PnP гауссовский денойзер (краесохраняющий bilateral в лог-пространстве)
        v_in = (x_hat - d_dual).astype(np.float32)
        z_hat = cv2.bilateralFilter(v_in, d=5, sigmaColor=float(sigma_g * 1.4), sigmaSpace=2.5).astype(np.float64)
        # Шаг 2: двойная переменная
        d_dual = d_dual + z_hat - x_hat
        # Шаг 3: точные шаги Ньютона для выпуклого z-Fisher правдоподобия (Eq. 19)
        target_p = z_hat + d_dual
        for _n in range(max(1, int(n_newton))):
            diff = np.clip(y - x_hat, -12.0, 12.0)
            e_diff = np.exp(diff)
            c = (lm + l1) * e_diff / (lm + l1 * e_diff)
            grad = beta * (x_hat - target_p) + l1 * (1.0 - c)
            hess = beta + l1 * c * (1.0 - (l1 / (lm + l1)) * c)
            x_hat = x_hat - grad / np.maximum(hess, 1e-6)

    out = np.exp(np.clip(x_hat, -8.0, 8.0)).astype(np.float32)
    return np.maximum(out, 1e-4)


def _run_ratio_rpn_v2_tiled(
    model: SAR_Ratio_RPN_ConvNeXt,
    ratio_img: np.ndarray,
    sigma_tgt: float,
    patch_size: int = 256,
    overlap: int = 32,
    batch_size: int = 8,
) -> np.ndarray:
    """Масштабно-эквивариантный тайловый инференс SAR_Ratio_RPN_ConvNeXt с кондиционированием на sigma_tgt."""
    source = np.maximum(np.asarray(ratio_img, dtype=np.float32), 1e-8)
    height, width = source.shape
    patch_size = max(32, min(int(patch_size), 1024))
    overlap = max(0, min(int(overlap), patch_size - 1))

    scale = max(float(np.mean(source)), 1e-6)
    norm = source / scale
    pad_h, pad_w = max(0, patch_size - height), max(0, patch_size - width)
    pad_mode = "reflect" if min(height, width) > 1 else "edge"
    padded = np.pad(norm, ((0, pad_h), (0, pad_w)), mode=pad_mode)
    padded_h, padded_w = padded.shape

    y_points = _dl_tile_starts(padded_h, patch_size, overlap)
    x_points = _dl_tile_starts(padded_w, patch_size, overlap)
    coords = [(y, x) for y in y_points for x in x_points]

    pixel_budget = 512 * 512
    effective_batch = 1 if patch_size >= 512 else max(1, min(int(batch_size), max(1, pixel_budget // (patch_size * patch_size))))

    accum = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight = np.zeros((padded_h, padded_w), dtype=np.float32)
    hann_1d = np.hanning(patch_size).astype(np.float32)
    hann_2d = np.outer(hann_1d, hann_1d) + np.float32(1e-4)

    target_device = next(model.parameters()).device
    use_amp = (target_device.type == "cuda") and (patch_size >= 64)

    with torch.inference_mode():
        for start in range(0, len(coords), effective_batch):
            chunk = coords[start : start + effective_batch]
            batch_np = np.stack(
                [np.ascontiguousarray(padded[y : y + patch_size, x : x + patch_size]) for y, x in chunk],
                axis=0,
            )[:, np.newaxis, :, :]
            tensor = torch.from_numpy(batch_np).to(target_device)
            sig_t = torch.full((tensor.shape[0], 1, 1, 1), float(sigma_tgt), device=target_device, dtype=tensor.dtype)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(tensor, sig_t).float().squeeze(1).cpu().numpy()
            for (y, x), out_tile in zip(chunk, outputs):
                accum[y : y + patch_size, x : x + patch_size] += out_tile * hann_2d
                weight[y : y + patch_size, x : x + patch_size] += hann_2d

    result = (accum[:height, :width] / np.maximum(weight[:height, :width], 1e-8)) * scale
    return np.maximum(result, 1e-6).astype(np.float32)


def _log_guided_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    radius: int = 4,
    eps_mult: float = 1.0,
    bias_correct: bool = True,
) -> np.ndarray:
    """Краесохраняющий Guided Filter (He et al. 2013) в лог-пространстве отношения (O(N) по пикселям)."""
    src = np.maximum(ratio_t.astype(np.float32), 1e-6)
    y = np.log(src)
    if float(np.var(y)) < 1e-10:
        return src.copy()
    ksize = 2 * max(1, int(radius)) + 1
    mean_i = cv2.boxFilter(y, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    mean_ii = cv2.boxFilter(y * y, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)
    eps = max(float(eps_mult) * float(sigma_tgt) * float(sigma_tgt), 1e-6)
    a = var_i / (var_i + eps)
    b = mean_i - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    q = mean_a * y + mean_b
    out = np.exp(np.clip(q, -8.0, 8.0)).astype(np.float32)
    if bias_correct:
        out *= float(np.mean(src) / max(float(np.mean(out)), 1e-8))
    return np.maximum(out, 1e-4)


def _log_nlm_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    h_mult: float = 0.85,
    template_win: int = 5,
    search_win: int = 15,
    bias_correct: bool = True,
) -> np.ndarray:
    """Нелокальное среднее OpenCV fastNlMeansDenoising в лог-пространстве отношения с калибровкой по sigma_tgt."""
    src = np.maximum(ratio_t.astype(np.float32), 1e-6)
    y = np.log(src)
    if float(np.var(y)) < 1e-10:
        return src.copy()
    lo = float(np.percentile(y, 0.2))
    hi = float(np.percentile(y, 99.8))
    span = max(hi - lo, 1e-4)
    u8 = np.clip((y - lo) / span * 255.0, 0.0, 255.0).astype(np.uint8)
    h_u8 = float(np.clip(float(h_mult) * float(sigma_tgt) * (255.0 / span), 1.0, 60.0))
    tw = int(template_win) | 1
    sw = int(search_win) | 1
    den_u8 = cv2.fastNlMeansDenoising(u8, None, h=h_u8, templateWindowSize=tw, searchWindowSize=sw)
    q = (den_u8.astype(np.float32) / 255.0) * span + lo
    out = np.exp(np.clip(q, -8.0, 8.0)).astype(np.float32)
    if bias_correct:
        out *= float(np.mean(src) / max(float(np.mean(out)), 1e-8))
    return np.maximum(out, 1e-4)


def _log_wavelet_bayes_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    wavelet: str = "db4",
    level: int = 3,
    thresh_mult: float = 1.0,
    bias_correct: bool = True,
) -> np.ndarray:
    """2D DWT BayesShrink в лог-пространстве отношения с точной теоретической дисперсией шума sigma_tgt^2."""
    src = np.maximum(ratio_t.astype(np.float32), 1e-6)
    y = np.log(src)
    if float(np.var(y)) < 1e-10:
        return src.copy()
    h, w = y.shape
    max_lvl = pywt.dwt_max_level(min(h, w), pywt.Wavelet(wavelet).dec_len)
    eff_lvl = max(1, min(int(level), max_lvl))
    coeffs = pywt.wavedec2(y, wavelet=wavelet, level=eff_lvl, mode="symmetric")
    sigma2 = float(sigma_tgt) * float(sigma_tgt)
    new_coeffs = [coeffs[0]]
    for detail_tuple in coeffs[1:]:
        shrunk = []
        for sub in detail_tuple:
            var_y = float(np.mean(sub * sub))
            sigma_x = math.sqrt(max(var_y - sigma2, 0.0))
            if sigma_x < 1e-5:
                # Чистый шум без значимой энергии сигнала в поддиапазоне
                t_val = float(np.max(np.abs(sub))) + 1e-6
            else:
                t_val = float(thresh_mult) * sigma2 / sigma_x
            shrunk.append(pywt.threshold(sub, value=t_val, mode="soft"))
        new_coeffs.append(tuple(shrunk))
    q = pywt.waverec2(new_coeffs, wavelet=wavelet, mode="symmetric")[:h, :w]
    out = np.exp(np.clip(q, -8.0, 8.0)).astype(np.float32)
    if bias_correct:
        out *= float(np.mean(src) / max(float(np.mean(out)), 1e-8))
    return np.maximum(out, 1e-4)


_BUILTIN_1CH_DENOISERS = frozenset({
    "none",
    "sd_nagao",
    "tau_p",
    "bilateral",
    "rulog_admm",
    "log_guided",
    "log_nlm",
    "log_wavelet_bayes",
    "ratio_rpn_v2",
    "rpn_trigamma",
    "gr2r_ext",
    "hybrid_ftv_nlm",
    "hybrid_gr2r_tv",
}) | EXTRA_DENOISER_NAMES


def _resolve_registry_name(ratio_denoiser: str) -> Optional[str]:
    """Проверяет, соответствует ли имя денойзера фильтру в FilterRegistry."""
    if ratio_denoiser in _BUILTIN_1CH_DENOISERS:
        return None
    name = ratio_denoiser[len("registry:"):] if ratio_denoiser.startswith("registry:") else ratio_denoiser
    try:
        spec = FilterRegistry.get(name)
    except KeyError:
        return None
    return name if spec is not None else None


def _execute_registry_ratio_pair(
    ratio_vv: np.ndarray,
    ratio_vh: np.ndarray,
    reg_name: str,
    l_ratio_eff: float,
    denoiser_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Вызывает любой односнимочный фильтр из FilterRegistry на паре отношений (VV, VH) с автокалибровкой looks."""
    spec = FilterRegistry.get(reg_name)
    if spec is None:
        raise ValueError(f"Фильтр '{reg_name}' не найден в FilterRegistry")
    sig_params = inspect.signature(spec.func).parameters
    kw: Dict[str, Any] = {}
    if "looks" in sig_params:
        kw["looks"] = float(l_ratio_eff)
    if denoiser_kwargs:
        kw.update(denoiser_kwargs)
    out_vv, out_vh = spec.execute(ratio_vv.astype(np.float32), ratio_vh.astype(np.float32), **kw)
    return (
        np.maximum(np.nan_to_num(out_vv, nan=1.0, posinf=1e3, neginf=1e-4), 1e-4).astype(np.float32),
        np.maximum(np.nan_to_num(out_vh, nan=1.0, posinf=1e3, neginf=1e-4), 1e-4).astype(np.float32),
    )


def _denoise_ratio_1ch(
    ratio_t: np.ndarray,
    looks: float,
    m_eff: float,
    super_mode: str,
    ratio_denoiser: str = "rpn_trigamma",
    weights_path: Optional[str] = None,
    sd_alpha: float = 0.20,
    sd_win: int = 5,
    sd_dist: str = "hellinger",
    tau_p_h: float = 1.8,
    tau_p_radius: int = 2,
    bilateral_sc: float = 0.35,
    rulog_admm_iter: int = 6,
    rulog_sigma_mult: float = 1.0,
    patch_size: int = 256,
    overlap: int = 32,
    target_device: Optional[torch.device] = None,
    denoiser_kwargs: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Выполняет фильтрацию отношения tau_t выбранным денойзером с точной калибровкой шума."""
    _mu_ln, var_ln, l_ratio_eff = ratio_noise_stats(looks, m_eff, super_mode=super_mode)
    sigma_tgt = math.sqrt(max(var_ln, 1e-4))
    dkw = dict(denoiser_kwargs or {})

    if ratio_denoiser == "none":
        return ratio_t.astype(np.float32)

    if ratio_denoiser == "sd_nagao":
        return _sd_nagao_tiled_1ch(
            ratio_t,
            looks=float(dkw.get("looks", l_ratio_eff)),
            alpha_sig=float(dkw.get("alpha_sig", sd_alpha)),
            dist_type=str(dkw.get("dist_type", sd_dist)),
            win=int(dkw.get("win", sd_win)),
        )

    if ratio_denoiser == "tau_p":
        tp_spec = FilterRegistry.get("tau_p")
        out_r, _ = tp_spec.execute(
            ratio_t,
            ratio_t,
            radius=int(dkw.get("radius", tau_p_radius)),
            h_param=float(dkw.get("h_param", tau_p_h)),
            looks=float(dkw.get("looks", l_ratio_eff)),
        )
        return out_r

    if ratio_denoiser == "bilateral":
        log_r = np.log(np.maximum(ratio_t.astype(np.float32), 1e-6))
        sc = float(dkw.get("sigma_color", bilateral_sc))
        ss = float(dkw.get("sigma_space", 2.5))
        d_win = int(dkw.get("d", 5))
        sm = cv2.bilateralFilter(log_r, d=d_win, sigmaColor=float(sc * sigma_tgt / 0.42), sigmaSpace=ss)
        out = np.exp(np.clip(sm, -8.0, 8.0)).astype(np.float32)
        out *= float(np.mean(ratio_t) / max(float(np.mean(out)), 1e-8))
        return np.maximum(out, 1e-4)

    if ratio_denoiser == "rulog_admm":
        l_den = max(looks * max(m_eff - (1.0 if super_mode == "loo" else 0.0), 1.0), 0.5)
        return _rulog_admm_1ch(
            ratio_t,
            looks_num=looks,
            looks_den=l_den,
            n_admm=int(dkw.get("n_admm", rulog_admm_iter)),
            n_newton=int(dkw.get("n_newton", 8)),
            sigma_mult=float(dkw.get("sigma_mult", rulog_sigma_mult)),
        )

    if ratio_denoiser == "log_guided":
        return _log_guided_1ch(
            ratio_t,
            sigma_tgt=sigma_tgt,
            radius=int(dkw.get("radius", 4)),
            eps_mult=float(dkw.get("eps_mult", 1.0)),
            bias_correct=bool(dkw.get("bias_correct", True)),
        )

    if ratio_denoiser == "log_nlm":
        return _log_nlm_1ch(
            ratio_t,
            sigma_tgt=sigma_tgt,
            h_mult=float(dkw.get("h_mult", 0.85)),
            template_win=int(dkw.get("template_win", 5)),
            search_win=int(dkw.get("search_win", 15)),
            bias_correct=bool(dkw.get("bias_correct", True)),
        )

    if ratio_denoiser == "log_wavelet_bayes":
        return _log_wavelet_bayes_1ch(
            ratio_t,
            sigma_tgt=sigma_tgt,
            wavelet=str(dkw.get("wavelet", "db4")),
            level=int(dkw.get("level", 3)),
            thresh_mult=float(dkw.get("thresh_mult", 1.0)),
            bias_correct=bool(dkw.get("bias_correct", True)),
        )

    if ratio_denoiser in EXTRA_DENOISER_NAMES:
        l_den = max(looks * max(m_eff - (1.0 if super_mode == "loo" else 0.0), 1.0), 0.5)
        return run_extra_ratio_denoiser_1ch(
            ratio_denoiser,
            ratio_t,
            sigma_tgt=sigma_tgt,
            looks_num=looks,
            looks_den=l_den,
            kwargs=dkw,
            device=target_device,
        )

    if ratio_denoiser == "gr2r_ext":
        wpath = weights_path or os.path.join(WEIGHTS_DIR, "sar_nafnet_gr2r.pth")
        model = load_rpn_model(wpath, arch="gr2r_nafnet", target_device=target_device)
        use_ratio_looks = bool(dkw.get("use_ratio_looks", False))
        l_eff = float(dkw.get("looks", l_ratio_eff if use_ratio_looks else looks))
        alpha_sp = float(dkw.get("alpha_split", 0.25))
        mc = int(dkw.get("mc_samples", 4))
        ps = int(dkw.get("patch_size", patch_size))
        ov = int(dkw.get("overlap", overlap))
        n_passes = max(1, int(dkw.get("n_passes", 1)))
        cur = ratio_t
        for pass_i in range(n_passes):
            cur = _run_gr2r_tiled(
                model, cur, patch_size=ps, overlap=ov, alpha_split=alpha_sp,
                mc_samples=mc, looks=l_eff, batch_size=int(dkw.get("batch_size", 16)),
                seed=12345 + pass_i * 997,
            )
        post_tv = float(dkw.get("post_tv_mult", 0.0))
        if post_tv > 0.0:
            cur = log_tv_chambolle_1ch(cur, sigma_tgt=sigma_tgt, weight_mult=post_tv, n_iter=25, bias_correct=True, device=target_device)
        post_bil = float(dkw.get("post_bilateral_sc", 0.0))
        if post_bil > 0.0:
            log_r = np.log(np.maximum(cur.astype(np.float32), 1e-6))
            sm = cv2.bilateralFilter(log_r, d=5, sigmaColor=float(post_bil * sigma_tgt / 0.42), sigmaSpace=2.5)
            out_b = np.exp(np.clip(sm, -8.0, 8.0)).astype(np.float32)
            out_b *= float(np.mean(cur) / max(float(np.mean(out_b)), 1e-8))
            cur = np.maximum(out_b, 1e-4)
        return cur

    if ratio_denoiser == "hybrid_ftv_nlm":
        # Каскад: мягкий GPU float32 NLM убирает коррелированный спекл -> GPU Chambolle-TV фиксирует резкие границы
        mid = log_nlm_gpu_1ch(ratio_t, sigma_tgt=sigma_tgt, patch_rad=2, search_rad=4, h_mult=float(dkw.get("h_mult", 0.70)), bias_correct=True, device=target_device)
        return log_tv_chambolle_1ch(mid, sigma_tgt=sigma_tgt, weight_mult=float(dkw.get("tv_mult", 0.35)), n_iter=25, bias_correct=True, device=target_device)

    if ratio_denoiser == "hybrid_gr2r_tv":
        wpath = weights_path or os.path.join(WEIGHTS_DIR, "sar_nafnet_gr2r.pth")
        model = load_rpn_model(wpath, arch="gr2r_nafnet", target_device=target_device)
        mid = _run_gr2r_tiled(model, ratio_t, patch_size=patch_size, overlap=overlap, alpha_split=float(dkw.get("alpha_split", 0.30)), mc_samples=int(dkw.get("mc_samples", 4)), looks=l_ratio_eff, batch_size=16)
        return log_tv_chambolle_1ch(mid, sigma_tgt=sigma_tgt, weight_mult=float(dkw.get("tv_mult", 0.45)), n_iter=25, bias_correct=True, device=target_device)

    if ratio_denoiser == "ratio_rpn_v2":
        wpath = weights_path or os.path.join(WEIGHTS_DIR, "rabasar_ablation", "ratio_rpn_v2_synth.pth")
        model = load_rpn_model(wpath, arch="ratio_rpn_v2", target_device=target_device)
        return _run_ratio_rpn_v2_tiled(model, ratio_t, sigma_tgt=sigma_tgt, patch_size=patch_size, overlap=overlap)

    if ratio_denoiser == "rpn_trigamma":
        wpath = weights_path or os.path.join(WEIGHTS_DIR, "sar_rpn_trigamma.pth")
        model = load_rpn_model(wpath, arch="rpn_trigamma", target_device=target_device)
        return _run_scale_equivariant_dl_tiled(model, ratio_t, patch_size=patch_size, overlap=overlap, alpha_split=0.0, mc_samples=1)

    reg_name = _resolve_registry_name(ratio_denoiser)
    if reg_name is not None:
        out_r, _ = _execute_registry_ratio_pair(ratio_t, ratio_t, reg_name, l_ratio_eff, dkw)
        return out_r

    raise ValueError(f"Неизвестный денойзер отношения: '{ratio_denoiser}'")


def apply_rabasar_variant(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[Sequence[np.ndarray]] = None,
    temporal_stack_vh: Optional[Sequence[np.ndarray]] = None,
    temporal_target_index: Optional[int] = None,
    temporal_positions: Optional[list[int]] = None,
    temporal_count: int = 0,
    super_mode: str = "am",
    blend_super: float = 0.0,
    ratio_denoiser: str = "sd_nagao",
    looks: float = 4.4,
    glr_thresh: float = 1.5,
    glr_win: int = 5,
    weights_path: Optional[str] = None,
    sd_alpha: float = 0.20,
    sd_win: int = 5,
    sd_dist: str = "hellinger",
    tau_p_h: float = 1.8,
    tau_p_radius: int = 2,
    bilateral_sc: float = 0.35,
    rulog_admm_iter: int = 6,
    rulog_sigma_mult: float = 1.0,
    patch_size: int = 256,
    overlap: int = 32,
    single_date_fallback: bool = True,
    target_device: Optional[torch.device] = None,
    denoiser_kwargs: Optional[Dict[str, Any]] = None,
    ratio_bias_correct: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Полный обобщённый пайплайн RABASAR для пары поляризаций (VV, VH)."""
    vv_f = np.maximum(np.asarray(vv, dtype=np.float32), 1e-8)
    vh_f = np.maximum(np.asarray(vh, dtype=np.float32), 1e-8)

    has_stack = (
        temporal_stack_vv is not None
        and temporal_stack_vh is not None
        and len(temporal_stack_vv) > 1
        and len(temporal_stack_vh) > 1
        and int(temporal_count) != 1
    )
    if not has_stack:
        if single_date_fallback:
            return (
                _sd_nagao_tiled_1ch(vv_f, looks=looks, alpha_sig=sd_alpha, dist_type=sd_dist, win=sd_win),
                _sd_nagao_tiled_1ch(vh_f, looks=looks, alpha_sig=sd_alpha, dist_type=sd_dist, win=sd_win),
            )
        return vv_f.copy(), vh_f.copy()

    frames_vv, t_idx_vv = _select_frames(vv_f, temporal_stack_vv, temporal_target_index, temporal_positions, temporal_count)
    frames_vh, t_idx_vh = _select_frames(vh_f, temporal_stack_vh, temporal_target_index, temporal_positions, temporal_count)

    # Шаг 1: суперизображения и карты отношений для VV и VH
    super_list = []
    ratio_list = []
    valid_list = []
    meff_list = []
    bs = float(np.clip(blend_super, 0.0, 1.0))

    for img_f, frames, t_idx, other_img, other_frames in (
        (vv_f, frames_vv, t_idx_vv, vh_f, frames_vh),
        (vh_f, frames_vh, t_idx_vh, vv_f, frames_vv),
    ):
        target_valid = img_f > 1e-5
        joint_ref = (other_img, other_frames) if super_mode in ("bwam_joint", "bwam_light") else None
        super_img, m_eff = build_super_image(
            img_f, frames, t_idx, super_mode=super_mode,
            looks=looks, glr_thresh=glr_thresh, glr_win=glr_win,
            joint_ref_frames=joint_ref,
        )
        if bs > 0.0:
            l_sup = looks * max(1.0, m_eff - (1.0 if super_mode in ("loo", "loo_light") else 0.0))
            super_smooth = _sd_nagao_tiled_1ch(super_img, looks=l_sup, alpha_sig=0.20, dist_type="hellinger", win=5)
            super_img = np.where(target_valid, (1.0 - bs) * super_img + bs * super_smooth, img_f).astype(np.float32)

        ratio_t = np.where(target_valid, np.clip(img_f / np.maximum(super_img, 1e-8), 1e-3, 1e3), 1.0).astype(np.float32)
        super_list.append(super_img)
        ratio_list.append(ratio_t)
        valid_list.append(target_valid)
        meff_list.append(m_eff)

    # Шаг 2: очистка отношений (2-канальный вызов для FilterRegistry или 1-канальный для встроенных)
    reg_name = _resolve_registry_name(ratio_denoiser)
    if reg_name is not None:
        dkw = dict(denoiser_kwargs or {})
        if reg_name == "tau_p":
            dkw.setdefault("radius", int(tau_p_radius))
            dkw.setdefault("h_param", float(tau_p_h))
        _, _, l_vv = ratio_noise_stats(looks, meff_list[0], super_mode=super_mode)
        _, _, l_vh = ratio_noise_stats(looks, meff_list[1], super_mode=super_mode)
        den_vv, den_vh = _execute_registry_ratio_pair(
            ratio_list[0], ratio_list[1], reg_name, 0.5 * (l_vv + l_vh), dkw
        )
        den_list = [den_vv, den_vh]
    else:
        den_list = [
            _denoise_ratio_1ch(
                ratio_list[i],
                looks=looks,
                m_eff=meff_list[i],
                super_mode=super_mode,
                ratio_denoiser=ratio_denoiser,
                weights_path=weights_path,
                sd_alpha=sd_alpha,
                sd_win=sd_win,
                sd_dist=sd_dist,
                tau_p_h=tau_p_h,
                tau_p_radius=tau_p_radius,
                bilateral_sc=bilateral_sc,
                rulog_admm_iter=rulog_admm_iter,
                rulog_sigma_mult=rulog_sigma_mult,
                patch_size=patch_size,
                overlap=overlap,
                target_device=target_device,
                denoiser_kwargs=denoiser_kwargs,
            )
            for i in (0, 1)
        ]

    # Шаг 3: опциональная коррекция смещения отношения на валидной маске и обратная реконструкция
    results = []
    for i, img_f in enumerate((vv_f, vh_f)):
        r_den = np.maximum(den_list[i], 1e-4)
        mask = valid_list[i]
        if ratio_bias_correct and np.any(mask):
            mean_in = float(np.mean(ratio_list[i][mask]))
            mean_out = float(np.mean(r_den[mask]))
            if mean_out > 1e-8 and mean_in > 1e-8:
                r_den = r_den * (mean_in / mean_out)
        out = np.where(mask, super_list[i] * r_den, img_f)
        results.append(np.maximum(out, 1e-8).astype(np.float32))

    return results[0], results[1]
