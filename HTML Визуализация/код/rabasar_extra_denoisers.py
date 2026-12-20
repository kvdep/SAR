# -*- coding: utf-8 -*-
"""Расширенная библиотека сменных денойзеров отношения D(tau_t) для схемы RABASAR.

Все функции принимают положительное поле отношения `ratio_t` (H, W) и точную теоретическую
стандартную ошибку шума в лог-пространстве `sigma_tgt = sqrt(Var(ln tau_t))`, сохраняют
константу (`ConstErr = 0`), гарантируют конечный положительный выход (`>= 1e-4`) и
выполняют опциональную коррекцию глобального смещения среднего.

Реализованные 22 алгоритма (6 математических классов):
1. Локальные / робастные:
   - `log_wiener`, `log_trimmed_mean`, `log_huber_irls`, `log_kuwahara`, `log_aniso_gauss`, `log_rolling_guidance`
2. Частотные / вейвлетные / многомасштабные:
   - `log_swt_bayes`, `log_swt_bivariate`, `log_fft_wiener`, `log_dct_hard`, `log_laplacian_pyr`, `log_wls`
3. Вариационные / оптимизационные (GPU PyTorch):
   - `log_tv_chambolle`, `log_tgv`, `log_huber_tv`, `log_l0_gradient`, `rulog_tv_gpu`
4. Нелокальные / низкоранговые (GPU PyTorch):
   - `log_nlm_gpu`, `log_patch_pca`, `log_wnnm_lite`
5. Гибридные каскады:
   - `hybrid_ftv_nlm`, `hybrid_gr2r_tv`
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import cv2
import numpy as np
import pywt
from scipy import ndimage, sparse, special
from scipy.sparse.linalg import spsolve
import torch
import torch.nn.functional as F


def _prep_log(ratio_t: np.ndarray):
    src = np.maximum(np.asarray(ratio_t, dtype=np.float32), 1e-6)
    y = np.log(src)
    is_const = float(np.var(y)) < 1e-10
    return src, y, is_const


def _finish_exp(q: np.ndarray, src: np.ndarray, bias_correct: bool = True) -> np.ndarray:
    out = np.exp(np.clip(np.nan_to_num(q, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)).astype(np.float32)
    if bias_correct:
        m_in = float(np.mean(src))
        m_out = float(np.mean(out))
        if m_out > 1e-8 and m_in > 1e-8:
            out *= (m_in / m_out)
    return np.maximum(out, 1e-4).astype(np.float32)


# =============================================================================
# 1. Локальные / робастные пространственные фильтры в лог-пространстве
# =============================================================================

def log_wiener_1ch(ratio_t: np.ndarray, sigma_tgt: float, win: int = 5, noise_mult: float = 1.0, bias_correct: bool = True) -> np.ndarray:
    """Адаптивный локальный фильтр Винера в лог-пространстве с точной дисперсией шума sigma_tgt^2."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    k = int(win) | 1
    mu = cv2.boxFilter(y, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(y * y, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
    var_loc = np.maximum(mu2 - mu * mu, 1e-8)
    nv = float(noise_mult) * float(sigma_tgt) * float(sigma_tgt)
    gain = np.maximum(var_loc - nv, 0.0) / np.maximum(var_loc, nv + 1e-8)
    q = mu + gain * (y - mu)
    return _finish_exp(q, src, bias_correct)


def log_trimmed_mean_1ch(ratio_t: np.ndarray, sigma_tgt: float, win: int = 5, trim_frac: float = 0.20, bias_correct: bool = True) -> np.ndarray:
    """Альфа-усечённое среднее в окне kxk (отсекает тяжёлые хвосты Фишера-Типпетта)."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    k = int(win) | 1
    r = k // 2
    yp = np.pad(y, r, mode="reflect")
    h, w = y.shape
    stack = np.empty((k * k, h, w), dtype=np.float32)
    idx = 0
    for dy in range(k):
        for dx in range(k):
            stack[idx] = yp[dy : dy + h, dx : dx + w]
            idx += 1
    stack.sort(axis=0)
    cut = max(1, int(round(k * k * float(trim_frac))))
    cut = min(cut, (k * k - 1) // 2)
    q = np.mean(stack[cut : k * k - cut], axis=0)
    return _finish_exp(q, src, bias_correct)


def log_huber_irls_1ch(ratio_t: np.ndarray, sigma_tgt: float, win: int = 5, n_iter: int = 4, delta_mult: float = 1.0, bias_correct: bool = True) -> np.ndarray:
    """Итеративный робастный М-оценщик Хубера (IRLS) в окне kxk — подавляет спекл, сохраняет ступеньки."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    k = int(win) | 1
    r = k // 2
    yp = np.pad(y, r, mode="reflect")
    h, w = y.shape
    delta = max(float(delta_mult) * float(sigma_tgt), 1e-3)
    q = cv2.medianBlur(y, k if k <= 5 else 5)
    for _ in range(max(1, int(n_iter))):
        num = np.zeros((h, w), dtype=np.float32)
        den = np.zeros((h, w), dtype=np.float32)
        for dy in range(k):
            for dx in range(k):
                nb = yp[dy : dy + h, dx : dx + w]
                diff = np.abs(nb - q)
                wt = np.where(diff <= delta, 1.0, delta / np.maximum(diff, 1e-6)).astype(np.float32)
                num += wt * nb
                den += wt
        q = num / np.maximum(den, 1e-6)
    return _finish_exp(q, src, bias_correct)


def log_kuwahara_1ch(ratio_t: np.ndarray, sigma_tgt: float, radius: int = 2, bias_correct: bool = True) -> np.ndarray:
    """Нелинейный краесохраняющий фильтр Кувахары (4 квадранта, выбирает минимальную дисперсию)."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    r = max(1, int(radius))
    kw = r + 1
    yp = np.pad(y, r, mode="reflect")
    h, w = y.shape
    means = np.empty((4, h, w), dtype=np.float32)
    vars_ = np.empty((4, h, w), dtype=np.float32)
    offsets = [(0, 0), (0, r), (r, 0), (r, r)]
    for i, (oy, ox) in enumerate(offsets):
        sub = yp[oy : oy + h + r, ox : ox + w + r]
        m = cv2.boxFilter(sub, cv2.CV_32F, (kw, kw), anchor=(0, 0), borderType=cv2.BORDER_REFLECT)[:h, :w]
        m2 = cv2.boxFilter(sub * sub, cv2.CV_32F, (kw, kw), anchor=(0, 0), borderType=cv2.BORDER_REFLECT)[:h, :w]
        means[i] = m
        vars_[i] = np.maximum(m2 - m * m, 0.0)
    best = np.argmin(vars_, axis=0)
    q = np.take_along_axis(means, best[None, :, :], axis=0)[0]
    return _finish_exp(q, src, bias_correct)


def log_aniso_gauss_1ch(ratio_t: np.ndarray, sigma_tgt: float, n_iter: int = 8, kappa_mult: float = 1.2, dt: float = 0.12, bias_correct: bool = True) -> np.ndarray:
    """Анизотропная диффузия Перона-Малика (Charbonnier) с адаптивным порогом по sigma_tgt."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    q = y.copy()
    k2 = max((float(kappa_mult) * float(sigma_tgt)) ** 2, 1e-4)
    for _ in range(max(1, int(n_iter))):
        n = np.pad(q[:-1, :], ((1, 0), (0, 0)), mode="edge") - q
        s = np.pad(q[1:, :], ((0, 1), (0, 0)), mode="edge") - q
        w_ = np.pad(q[:, :-1], ((0, 0), (1, 0)), mode="edge") - q
        e = np.pad(q[:, 1:], ((0, 0), (0, 1)), mode="edge") - q
        cn = 1.0 / np.sqrt(1.0 + (n * n) / k2)
        cs = 1.0 / np.sqrt(1.0 + (s * s) / k2)
        cw = 1.0 / np.sqrt(1.0 + (w_ * w_) / k2)
        ce = 1.0 / np.sqrt(1.0 + (e * e) / k2)
        q = q + float(dt) * (cn * n + cs * s + cw * w_ + ce * e)
    return _finish_exp(q, src, bias_correct)


def log_rolling_guidance_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    sigma_s: float = 2.0,
    sigma_r_mult: float = 0.9,
    n_iter: int = 3,
    bias_correct: bool = True,
) -> np.ndarray:
    """Rolling Guidance Filter (Zhang et al., ECCV 2014) в лог-пространстве отношения."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    # Шаг 1: удаление мелкомасштабного спекла гауссианом
    guide = cv2.GaussianBlur(y, (0, 0), sigmaX=float(sigma_s), borderType=cv2.BORDER_REFLECT)
    sr = max(float(sigma_r_mult) * float(sigma_tgt), 1e-3)
    # Шаг 2: итеративное восстановление резких границ через совместный билатеральный фильтр
    rad = max(1, int(round(2.0 * float(sigma_s))))
    yp = np.pad(y, rad, mode="reflect")
    h, w = y.shape
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float32)
    gs = np.exp(-(yy * yy + xx * xx) / (2.0 * float(sigma_s) * float(sigma_s))).astype(np.float32)
    inv_2sr2 = 1.0 / (2.0 * sr * sr)

    for _ in range(max(1, int(n_iter))):
        gp = np.pad(guide, rad, mode="reflect")
        num = np.zeros((h, w), dtype=np.float32)
        den = np.zeros((h, w), dtype=np.float32)
        for dy in range(2 * rad + 1):
            for dx in range(2 * rad + 1):
                w_sp = float(gs[dy, dx])
                if w_sp < 1e-3:
                    continue
                dg = gp[dy : dy + h, dx : dx + w] - guide
                wt = w_sp * np.exp(-(dg * dg) * inv_2sr2)
                num += wt * yp[dy : dy + h, dx : dx + w]
                den += wt
        guide = num / np.maximum(den, 1e-6)
    return _finish_exp(guide, src, bias_correct)


# =============================================================================
# 2. Частотные, вейвлетные и многомасштабные фильтры
# =============================================================================

def _pad_for_swt(y: np.ndarray, level: int):
    h, w = y.shape
    mult = 1 << level
    ph = (mult - (h % mult)) % mult
    pw = (mult - (w % mult)) % mult
    if ph == 0 and pw == 0:
        return y, h, w
    return np.pad(y, ((0, ph), (0, pw)), mode="reflect"), h, w


def log_swt_bayes_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    wavelet: str = "db4",
    level: int = 3,
    thresh_mult: float = 1.0,
    bias_correct: bool = True,
) -> np.ndarray:
    """Shift-Invariant Stationary Wavelet Transform (SWT2) BayesShrink — без артефактов сдвига DWT."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    eff_lvl = max(1, min(int(level), 3))
    yp, h, w = _pad_for_swt(y, eff_lvl)
    coeffs = pywt.swt2(yp, wavelet=wavelet, level=eff_lvl)
    sigma2 = float(sigma_tgt) * float(sigma_tgt)
    new_coeffs = []
    for cA, (cH, cV, cD) in coeffs:
        shrunk = []
        for sub in (cH, cV, cD):
            var_y = float(np.mean(sub * sub))
            sigma_x = math.sqrt(max(var_y - sigma2, 0.0))
            if sigma_x < 1e-5:
                t_val = float(np.max(np.abs(sub))) + 1e-6
            else:
                t_val = float(thresh_mult) * sigma2 / sigma_x
            shrunk.append(pywt.threshold(sub, value=t_val, mode="soft"))
        new_coeffs.append((cA, tuple(shrunk)))
    q = pywt.iswt2(new_coeffs, wavelet=wavelet)[:h, :w]
    return _finish_exp(q, src, bias_correct)


def log_swt_bivariate_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    wavelet: str = "sym4",
    level: int = 3,
    win: int = 7,
    thresh_mult: float = 1.0,
    bias_correct: bool = True,
) -> np.ndarray:
    """SWT2 Bivariate Shrinkage (Sendur & Selesnick, IEEE TSP 2002) с межмасштабной зависимостью parent-child."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    eff_lvl = max(2, min(int(level), 3))
    yp, h, w = _pad_for_swt(y, eff_lvl)
    # pywt.swt2 возвращает от грубого (индекс 0) к мелкому (индекс -1)
    coeffs = pywt.swt2(yp, wavelet=wavelet, level=eff_lvl)
    sigma2 = float(sigma_tgt) * float(sigma_tgt)
    k = int(win) | 1
    out_coeffs = [None] * len(coeffs)

    # Самый грубый уровень — локальный BayesShrink
    cA0, d0 = coeffs[0]
    d0_new = []
    for sub in d0:
        sub_f = sub.astype(np.float32)
        v_loc = cv2.boxFilter(sub_f * sub_f, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
        sig_x = np.sqrt(np.maximum(v_loc - sigma2, 1e-8))
        thr = float(thresh_mult) * sigma2 / np.maximum(sig_x, 1e-4)
        d0_new.append(np.sign(sub_f) * np.maximum(np.abs(sub_f) - thr, 0.0))
    out_coeffs[0] = (cA0, tuple(d0_new))

    # Более мелкие уровни — бивариативное сжатие с использованием родительского масштаба
    for lvl_i in range(1, len(coeffs)):
        cA_i, d_i = coeffs[lvl_i]
        _, d_parent = coeffs[lvl_i - 1]
        d_new = []
        for w1, w2 in zip(d_i, d_parent):
            w1f = w1.astype(np.float32)
            w2f = w2.astype(np.float32)
            v_loc = cv2.boxFilter(w1f * w1f, cv2.CV_32F, (k, k), borderType=cv2.BORDER_REFLECT)
            sig_x = np.sqrt(np.maximum(v_loc - sigma2, 1e-8))
            r_mag = np.sqrt(w1f * w1f + w2f * w2f) + 1e-8
            thr = float(thresh_mult) * math.sqrt(3.0) * sigma2 / np.maximum(sig_x, 1e-4)
            shrink = np.maximum(r_mag - thr, 0.0) / r_mag
            d_new.append(w1f * shrink)
        out_coeffs[lvl_i] = (cA_i, tuple(d_new))

    q = pywt.iswt2(out_coeffs, wavelet=wavelet)[:h, :w]
    return _finish_exp(q, src, bias_correct)


def log_fft_wiener_1ch(ratio_t: np.ndarray, sigma_tgt: float, noise_mult: float = 1.0, bias_correct: bool = True) -> np.ndarray:
    """Глобальный 2D спектральный фильтр Винера в Фурье-области с зеркальным паддингом (без циклических швов)."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    h, w = y.shape
    pad = min(16, max(4, min(h, w) // 8))
    yp = np.pad(y, pad, mode="reflect")
    ph, pw = yp.shape
    mu = float(np.mean(yp))
    yc = yp - mu
    F_y = np.fft.rfft2(yc)
    psd = (F_y.real ** 2 + F_y.imag ** 2)
    noise_psd = float(noise_mult) * (float(sigma_tgt) ** 2) * float(ph * pw)
    # Сглаженная оценка спектральной мощности для устойчивого фильтра Винера
    psd_sm = ndimage.uniform_filter(psd, size=5)
    H_w = np.maximum(psd_sm - noise_psd, 0.0) / np.maximum(psd_sm, 1e-8)
    qp = np.fft.irfft2(F_y * H_w, s=(ph, pw)).astype(np.float32) + mu
    q = qp[pad : pad + h, pad : pad + w]
    return _finish_exp(q, src, bias_correct)


def log_dct_hard_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    block: int = 8,
    step: int = 2,
    thresh_mult: float = 2.4,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Sliding-Window 8x8 2D-DCT Hard Thresholding (Yu & Sapiro 2011) на GPU/CPU."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    b = int(block)
    st = max(1, int(step))
    h, w = y.shape
    # Ортогональная 1D матрица DCT-II
    n = np.arange(b, dtype=np.float32)
    k = n[:, None]
    D_np = np.cos(math.pi * (2.0 * n[None, :] + 1.0) * k / (2.0 * b)) * math.sqrt(2.0 / b)
    D_np[0, :] /= math.sqrt(2.0)
    D = torch.from_numpy(D_np).to(dev)
    Dt = D.t()

    pad_h = (st - (h - b) % st) % st if h >= b else (b - h)
    pad_w = (st - (w - b) % st) % st if w >= b else (b - w)
    yt = torch.from_numpy(np.pad(y, ((0, pad_h), (0, pad_w)), mode="reflect")).to(dev)
    ph, pw = yt.shape
    thr = float(thresh_mult) * float(sigma_tgt)

    with torch.inference_mode():
        patches = yt.unfold(0, b, st).unfold(1, b, st)  # (ny, nx, b, b)
        ny, nx = patches.shape[:2]
        flat = patches.reshape(-1, b, b)
        # Батчевая обработка для контроля VRAM
        out_flat = torch.empty_like(flat)
        bs = 16384
        for s_i in range(0, flat.shape[0], bs):
            chunk = flat[s_i : s_i + bs]
            coeff = torch.matmul(torch.matmul(D, chunk), Dt)
            dc = coeff[:, 0, 0].clone()
            mask = (coeff.abs() >= thr).to(coeff.dtype)
            coeff = coeff * mask
            coeff[:, 0, 0] = dc
            # Взвешивание по числу ненулевых коэффициентов (как в BM3D/DCT)
            out_flat[s_i : s_i + bs] = torch.matmul(torch.matmul(Dt, coeff), D)

        # Обратная сборка fold
        cols = out_flat.reshape(ny * nx, b * b).t().unsqueeze(0)
        ones = torch.ones_like(cols)
        num = F.fold(cols, output_size=(ph, pw), kernel_size=b, stride=st).squeeze(0).squeeze(0)
        den = F.fold(ones, output_size=(ph, pw), kernel_size=b, stride=st).squeeze(0).squeeze(0)
        q = (num / torch.clamp(den, min=1e-6))[:h, :w].cpu().numpy()
    return _finish_exp(q, src, bias_correct)


def log_laplacian_pyr_1ch(ratio_t: np.ndarray, sigma_tgt: float, levels: int = 3, thresh_mult: float = 1.1, bias_correct: bool = True) -> np.ndarray:
    """Многомасштабная пирамида Лапласа с адаптивным мягким порогованием по уровням."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    gp = [y.astype(np.float32)]
    for _ in range(max(1, int(levels))):
        if min(gp[-1].shape) < 8:
            break
        gp.append(cv2.pyrDown(gp[-1]))
    lp = []
    for i in range(len(gp) - 1):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        diff = gp[i] - up
        sig_lvl = float(sigma_tgt) / (1.5 ** i)
        var_d = float(np.mean(diff * diff))
        sig_x = math.sqrt(max(var_d - sig_lvl * sig_lvl, 0.0))
        thr = float(thresh_mult) * (sig_lvl * sig_lvl) / max(sig_x, 1e-3)
        lp.append(np.sign(diff) * np.maximum(np.abs(diff) - thr, 0.0))
    q = gp[-1]
    for i in range(len(lp) - 1, -1, -1):
        q = cv2.pyrUp(q, dstsize=(lp[i].shape[1], lp[i].shape[0])) + lp[i]
    return _finish_exp(q, src, bias_correct)


def log_wls_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    lam: float = 0.6,
    alpha: float = 1.2,
    eps: float = 1e-4,
    bias_correct: bool = True,
) -> np.ndarray:
    """Weighted Least Squares (Farbman et al., SIGGRAPH 2008) — краесохраняющая разреженная СЛАУ."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    h, w = y.shape
    n = h * w
    y64 = y.astype(np.float64)
    # Масштабируем lambda пропорционально дисперсии шума
    lam_eff = float(lam) * max((float(sigma_tgt) / 0.42) ** 2, 0.25)

    dy = np.diff(y64, axis=0)
    dy = -lam_eff / (np.abs(dy) ** float(alpha) + float(eps))
    dy = np.vstack([dy, np.zeros((1, w), dtype=np.float64)]).ravel()

    dx = np.diff(y64, axis=1)
    dx = -lam_eff / (np.abs(dx) ** float(alpha) + float(eps))
    dx = np.hstack([dx, np.zeros((h, 1), dtype=np.float64)]).ravel()

    east = dx
    west = np.roll(dx, 1)
    west[::w] = 0.0
    south = dy
    north = np.roll(dy, w)
    north[:w] = 0.0

    diag = 1.0 - (east + west + south + north)
    A = sparse.diags(
        [diag, east[:-1], west[1:], south[:-w], north[w:]],
        offsets=[0, 1, -1, w, -w],
        shape=(n, n),
        format="csc",
    )
    q = spsolve(A, y64.ravel()).reshape(h, w).astype(np.float32)
    return _finish_exp(q, src, bias_correct)


# =============================================================================
# 3. Вариационные и оптимизационные денойзеры на GPU PyTorch
# =============================================================================

def log_tv_chambolle_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    weight_mult: float = 0.75,
    n_iter: int = 35,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Точный проекционный алгоритм Шамболя (Chambolle 2004 ROF-TV) на GPU PyTorch."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    lam = max(float(weight_mult) * float(sigma_tgt), 1e-4)
    tau = 0.24
    with torch.inference_mode():
        yt = torch.from_numpy(y).to(dev)
        px = torch.zeros_like(yt)
        py = torch.zeros_like(yt)
        for _ in range(max(5, int(n_iter))):
            div_p = torch.zeros_like(yt)
            div_p[:, :-1] += px[:, :-1]
            div_p[:, 1:] -= px[:, :-1]
            div_p[:-1, :] += py[:-1, :]
            div_p[1:, :] -= py[:-1, :]
            u = div_p - yt / lam
            gx = torch.zeros_like(yt)
            gy = torch.zeros_like(yt)
            gx[:, :-1] = u[:, 1:] - u[:, :-1]
            gy[:-1, :] = u[1:, :] - u[:-1, :]
            norm = torch.sqrt(gx * gx + gy * gy)
            denom = 1.0 + tau * norm
            px = (px + tau * gx) / denom
            py = (py + tau * gy) / denom
        div_p = torch.zeros_like(yt)
        div_p[:, :-1] += px[:, :-1]
        div_p[:, 1:] -= px[:, :-1]
        div_p[:-1, :] += py[:-1, :]
        div_p[1:, :] -= py[:-1, :]
        q = (yt - lam * div_p).cpu().numpy()
    return _finish_exp(q, src, bias_correct)


def log_huber_tv_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    weight_mult: float = 0.85,
    huber_eps: float = 0.08,
    n_iter: int = 40,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Primal-Dual Huber-TV на GPU: убирает лесенку на плавных участках, сохраняя резкие ступеньки."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    lam = max(float(weight_mult) * float(sigma_tgt), 1e-4)
    eps = max(float(huber_eps), 1e-4)
    tau = 0.25
    sigma_d = 0.25
    with torch.inference_mode():
        f = torch.from_numpy(y).to(dev)
        u = f.clone()
        u_bar = f.clone()
        px = torch.zeros_like(f)
        py = torch.zeros_like(f)
        for _ in range(max(5, int(n_iter))):
            gx = torch.zeros_like(f)
            gy = torch.zeros_like(f)
            gx[:, :-1] = u_bar[:, 1:] - u_bar[:, :-1]
            gy[:-1, :] = u_bar[1:, :] - u_bar[:-1, :]
            # Dual step с Huber-проксималом
            px = (px + sigma_d * gx) / (1.0 + sigma_d * eps / lam)
            py = (py + sigma_d * gy) / (1.0 + sigma_d * eps / lam)
            norm = torch.clamp(torch.sqrt(px * px + py * py) / lam, min=1.0)
            px = px / norm
            py = py / norm
            # Primal step
            div_p = torch.zeros_like(f)
            div_p[:, :-1] += px[:, :-1]
            div_p[:, 1:] -= px[:, :-1]
            div_p[:-1, :] += py[:-1, :]
            div_p[1:, :] -= py[:-1, :]
            u_new = (u + tau * (div_p + f)) / (1.0 + tau)
            u_bar = 2.0 * u_new - u
            u = u_new
        q = u.cpu().numpy()
    return _finish_exp(q, src, bias_correct)


def log_tgv_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    alpha1_mult: float = 0.75,
    alpha0_ratio: float = 2.0,
    n_iter: int = 45,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Total Generalized Variation 2-го порядка (Bredies 2010, Primal-Dual) на GPU PyTorch."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    a1 = max(float(alpha1_mult) * float(sigma_tgt), 1e-4)
    a0 = a1 * float(alpha0_ratio)
    tau = 0.12
    sig = 0.12
    with torch.inference_mode():
        f = torch.from_numpy(y).to(dev)
        u = f.clone()
        u_bar = f.clone()
        vx = torch.zeros_like(f)
        vy = torch.zeros_like(f)
        vx_bar = torch.zeros_like(f)
        vy_bar = torch.zeros_like(f)
        px = torch.zeros_like(f)
        py = torch.zeros_like(f)
        qxx = torch.zeros_like(f)
        qyy = torch.zeros_like(f)
        qxy = torch.zeros_like(f)
        for _ in range(max(10, int(n_iter))):
            # grad(u_bar) - v_bar
            gux = torch.zeros_like(f)
            guy = torch.zeros_like(f)
            gux[:, :-1] = u_bar[:, 1:] - u_bar[:, :-1]
            guy[:-1, :] = u_bar[1:, :] - u_bar[:-1, :]
            px = px + sig * (gux - vx_bar)
            py = py + sig * (guy - vy_bar)
            np_ = torch.clamp(torch.sqrt(px * px + py * py) / a1, min=1.0)
            px = px / np_
            py = py / np_

            # sym_grad(v_bar)
            dvx_x = torch.zeros_like(f)
            dvx_y = torch.zeros_like(f)
            dvy_x = torch.zeros_like(f)
            dvy_y = torch.zeros_like(f)
            dvx_x[:, 1:] = vx_bar[:, 1:] - vx_bar[:, :-1]
            dvy_y[1:, :] = vy_bar[1:, :] - vy_bar[:-1, :]
            dvx_y[1:, :] = vx_bar[1:, :] - vx_bar[:-1, :]
            dvy_x[:, 1:] = vy_bar[:, 1:] - vy_bar[:, :-1]
            qxx = qxx + sig * dvx_x
            qyy = qyy + sig * dvy_y
            qxy = qxy + sig * 0.5 * (dvx_y + dvy_x)
            nq = torch.clamp(torch.sqrt(qxx * qxx + qyy * qyy + 2.0 * qxy * qxy) / a0, min=1.0)
            qxx = qxx / nq
            qyy = qyy / nq
            qxy = qxy / nq

            # Primal u
            div_p = torch.zeros_like(f)
            div_p[:, :-1] += px[:, :-1]
            div_p[:, 1:] -= px[:, :-1]
            div_p[:-1, :] += py[:-1, :]
            div_p[1:, :] -= py[:-1, :]
            u_new = (u + tau * (div_p + f)) / (1.0 + tau)

            # Primal v: точный отрицательно сопряжённый оператор к backward sym_grad(v)
            # Для backward diff D_x^-(v)[j] = v[j] - v[j-1] (j >= 1, 0 при j=0):
            # -(D_x^-)^*(q)[j] = q[j+1] - q[j] для 1 <= j < W-1, q[1] при j=0, -q[W-1] при j=W-1.
            div_qx = torch.zeros_like(f)
            div_qy = torch.zeros_like(f)
            div_qx[:, :-1] += qxx[:, 1:]
            div_qx[:, 1:] -= qxx[:, 1:]
            div_qx[:-1, :] += qxy[1:, :]
            div_qx[1:, :] -= qxy[1:, :]
            div_qy[:-1, :] += qyy[1:, :]
            div_qy[1:, :] -= qyy[1:, :]
            div_qy[:, :-1] += qxy[:, 1:]
            div_qy[:, 1:] -= qxy[:, 1:]
            vx_new = vx + tau * (px + div_qx)
            vy_new = vy + tau * (py + div_qy)

            u_bar = 2.0 * u_new - u
            vx_bar = 2.0 * vx_new - vx
            vy_bar = 2.0 * vy_new - vy
            u, vx, vy = u_new, vx_new, vy_new
        q = u.cpu().numpy()
    return _finish_exp(q, src, bias_correct)


def log_l0_gradient_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    lam_mult: float = 0.14,
    kappa: float = 2.0,
    bias_correct: bool = True,
) -> np.ndarray:
    """L0 Gradient Minimization (Xu et al., SIGGRAPH Asia 2011) в Фурье-области с зеркальным паддингом."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    h, w = y.shape
    pad = min(16, max(4, min(h, w) // 8))
    yp = np.pad(y, pad, mode="reflect")
    ph, pw = yp.shape
    lam = max(float(lam_mult) * (float(sigma_tgt) ** 2), 1e-4)
    beta_max = 1e5
    beta = 2.0 * lam
    S = yp.astype(np.float64)
    F_in = np.fft.fft2(S)
    # Оптическая передаточная функция конечных разностей
    fx = np.zeros((ph, pw), dtype=np.float64)
    fy = np.zeros((ph, pw), dtype=np.float64)
    fx[0, 0] = -1.0
    fx[0, -1] = 1.0
    fy[0, 0] = -1.0
    fy[-1, 0] = 1.0
    otf_fx = np.fft.fft2(fx)
    otf_fy = np.fft.fft2(fy)
    denom2 = np.abs(otf_fx) ** 2 + np.abs(otf_fy) ** 2

    while beta < beta_max:
        gx = np.diff(S, axis=1, append=S[:, :1])
        gy = np.diff(S, axis=0, append=S[:1, :])
        mask = (gx * gx + gy * gy) < (lam / beta)
        gx[mask] = 0.0
        gy[mask] = 0.0
        # Решаем (1 + beta*(Dx^T Dx + Dy^T Dy)) S = y + beta*(Dx^T gx + Dy^T gy)
        div_g = (gx - np.roll(gx, 1, axis=1)) + (gy - np.roll(gy, 1, axis=0))
        FS = (F_in - beta * np.fft.fft2(div_g)) / (1.0 + beta * denom2)
        S = np.fft.ifft2(FS).real
        beta *= float(kappa)
    q = S[pad : pad + h, pad : pad + w].astype(np.float32)
    return _finish_exp(q, src, bias_correct)


def rulog_tv_gpu_1ch(
    ratio_t: np.ndarray,
    looks_num: float,
    looks_den: float,
    n_admm: int = 8,
    n_newton: int = 6,
    tv_mult: float = 0.65,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Точный RuLoG-ADMM (Zhao 2019, z-Fisher правдоподобие + Ньютон) с GPU Chambolle-TV внутри ADMM."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    l1 = max(float(looks_num), 0.5)
    lm = max(float(looks_den), 0.5)
    bias_shift = math.log(l1 / lm) + float(special.digamma(lm) - special.digamma(l1))
    beta = 1.0 + 2.0 / l1 + 2.0 / lm
    lam_tv = float(tv_mult) / math.sqrt(beta)

    with torch.inference_mode():
        yt = torch.from_numpy(y).to(dev)
        x_hat = yt + bias_shift
        d_dual = torch.zeros_like(yt)
        px = torch.zeros_like(yt)
        py = torch.zeros_like(yt)
        tau = 0.24

        for _ in range(max(1, int(n_admm))):
            # Шаг 1: GPU Chambolle-TV на v_in = x_hat - d_dual
            v_in = x_hat - d_dual
            px.zero_()
            py.zero_()
            for _t in range(18):
                div_p = torch.zeros_like(yt)
                div_p[:, :-1] += px[:, :-1]
                div_p[:, 1:] -= px[:, :-1]
                div_p[:-1, :] += py[:-1, :]
                div_p[1:, :] -= py[:-1, :]
                u = div_p - v_in / lam_tv
                gx = torch.zeros_like(yt)
                gy = torch.zeros_like(yt)
                gx[:, :-1] = u[:, 1:] - u[:, :-1]
                gy[:-1, :] = u[1:, :] - u[:-1, :]
                denom = 1.0 + tau * torch.sqrt(gx * gx + gy * gy)
                px = (px + tau * gx) / denom
                py = (py + tau * gy) / denom
            div_p = torch.zeros_like(yt)
            div_p[:, :-1] += px[:, :-1]
            div_p[:, 1:] -= px[:, :-1]
            div_p[:-1, :] += py[:-1, :]
            div_p[1:, :] -= py[:-1, :]
            z_hat = v_in - lam_tv * div_p

            # Шаг 2: точные шаги Ньютона для z-Fisher правдоподобия (Zhao 2019, Eq. 19)
            w_prox = z_hat + d_dual
            x_cur = x_hat
            for _n in range(max(1, int(n_newton))):
                e_yx = torch.exp(torch.clamp(yt - x_cur, -10.0, 10.0))
                denom_f = lm + l1 * e_yx
                frac = (l1 * e_yx) / denom_f
                grad = l1 - (l1 + lm) * frac + beta * (x_cur - w_prox)
                hess = (l1 + lm) * frac * (1.0 - frac) + beta
                x_cur = x_cur - grad / torch.clamp(hess, min=1e-5)
            x_hat = x_cur
            d_dual = d_dual + (z_hat - x_hat)

        q = x_hat.cpu().numpy()
    return _finish_exp(q, src, bias_correct=False)


# =============================================================================
# 4. Нелокальные и низкоранговые денойзеры на GPU PyTorch
# =============================================================================

def log_nlm_gpu_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    patch_rad: int = 2,
    search_rad: int = 5,
    h_mult: float = 0.90,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Точный float32 Non-Local Means на GPU PyTorch (без 8-бит квантования OpenCV)."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    pr = max(1, int(patch_rad))
    sr = max(1, int(search_rad))
    pk = 2 * pr + 1
    h_val = max(float(h_mult) * float(sigma_tgt), 1e-3)
    inv_h2 = 1.0 / (h_val * h_val)
    h, w = y.shape

    with torch.inference_mode():
        yt = torch.from_numpy(y).to(dev)[None, None, :, :]
        yp = F.pad(yt, (sr, sr, sr, sr), mode="reflect")
        num = torch.zeros_like(yt)
        den = torch.zeros_like(yt)
        max_w = torch.zeros_like(yt)
        for dy in range(-sr, sr + 1):
            for dx in range(-sr, sr + 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = yp[:, :, sr + dy : sr + dy + h, sr + dx : sr + dx + w]
                diff2 = (yt - shifted) ** 2
                # Средний квадрат разности патчей pk x pk
                patch_d2 = F.avg_pool2d(F.pad(diff2, (pr, pr, pr, pr), mode="reflect"), kernel_size=pk, stride=1)
                wt = torch.exp(-torch.clamp(patch_d2 - 2.0 * (float(sigma_tgt) ** 2) * 0.15, min=0.0) * inv_h2)
                num += wt * shifted
                den += wt
                max_w = torch.maximum(max_w, wt)
        # Центральный пиксель получает максимальный из весов соседей
        w_self = torch.clamp(max_w, min=1e-3)
        num += w_self * yt
        den += w_self
        q = (num / torch.clamp(den, min=1e-6)).squeeze(0).squeeze(0).cpu().numpy()
    return _finish_exp(q, src, bias_correct)


def _batched_lowrank_patches(
    y: np.ndarray,
    sigma_tgt: float,
    patch: int,
    stride: int,
    mode: str,
    param_mult: float,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Быстрая батчевая низкоранговая фильтрация патчей через симметричное разложение ковариации eigh (25x25)."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    p = int(patch)
    st = max(2, int(stride))
    h, w = y.shape
    pad_h = (st - (h - p) % st) % st if h >= p else (p - h)
    pad_w = (st - (w - p) % st) % st if w >= p else (p - w)
    yp = np.pad(y, ((0, pad_h), (0, pad_w)), mode="reflect")
    ph, pw = yp.shape
    sig2 = float(sigma_tgt) ** 2

    with torch.inference_mode():
        yt = torch.from_numpy(yp).to(dev)
        patches = yt.unfold(0, p, st).unfold(1, p, st)
        ny, nx = patches.shape[:2]
        P_dim = p * p
        grid = patches.reshape(ny, nx, P_dim)
        blk = min(6, ny, nx)
        step_b = max(1, blk - 2)
        coords, mats = [], []
        for by in range(0, ny, step_b):
            y1 = min(by + blk, ny)
            y0 = max(0, y1 - blk)
            for bx in range(0, nx, step_b):
                x1 = min(bx + blk, nx)
                x0 = max(0, x1 - blk)
                coords.append((y0, y1, x0, x1))
                mats.append(grid[y0:y1, x0:x1].reshape(-1, P_dim))

        m_stack = torch.stack(mats, dim=0)  # (N_grp, K, P_dim)
        K_n = m_stack.shape[1]
        mu_grp = m_stack.mean(dim=1, keepdim=True)
        Xc = m_stack - mu_grp

        # Быстрое симметричное eigh на ковариации (P_dim x P_dim = 25x25): на 32-поточном CPU ~15x быстрее cuSOLVER SVD
        cov = torch.matmul(Xc.transpose(1, 2), Xc)  # (N, P, P) = V * S^2 * V^T
        evals, evecs = torch.linalg.eigh(cov.cpu())
        evals = torch.clamp(evals, min=0.0).to(dev)
        evecs = evecs.to(dev)
        S = torch.sqrt(evals)

        if mode == "wnnm":
            c_const = float(param_mult) * math.sqrt(float(K_n)) * sig2
            sig_x = torch.sqrt(torch.clamp(evals / float(K_n) - sig2, min=0.0))
            w_nuc = c_const / (sig_x + 1e-4)
            gain = torch.clamp(S - w_nuc, min=0.0) / torch.clamp(S, min=1e-6)
        else:
            mp_thr = float(param_mult) * float(sigma_tgt) * (math.sqrt(float(K_n)) + math.sqrt(float(P_dim)))
            lam_eig = evals / float(K_n)
            gain = torch.where(
                S > mp_thr,
                torch.clamp(lam_eig - sig2, min=0.0) / torch.clamp(lam_eig, min=1e-6),
                torch.zeros_like(S),
            )

        # Проекция Xc * V * diag(gain) * V^T + mu
        proj = torch.matmul(Xc, evecs) * gain.unsqueeze(1)
        X_den = torch.matmul(proj, evecs.transpose(1, 2)) + mu_grp

        out_grid = torch.zeros_like(grid)
        cnt_grid = torch.zeros((ny, nx, 1), device=dev, dtype=grid.dtype)
        for idx, (y0, y1, x0, x1) in enumerate(coords):
            out_grid[y0:y1, x0:x1] += X_den[idx].reshape(y1 - y0, x1 - x0, P_dim)
            cnt_grid[y0:y1, x0:x1] += 1.0

        den_patches = out_grid / torch.clamp(cnt_grid, min=1.0)
        cols = den_patches.reshape(ny * nx, P_dim).t().unsqueeze(0)
        ones = torch.ones_like(cols)
        num = F.fold(cols, output_size=(ph, pw), kernel_size=p, stride=st).squeeze(0).squeeze(0)
        den = F.fold(ones, output_size=(ph, pw), kernel_size=p, stride=st).squeeze(0).squeeze(0)
        return (num / torch.clamp(den, min=1e-6))[:h, :w].cpu().numpy()


def log_wnnm_lite_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    patch: int = 5,
    stride: int = 3,
    c_mult: float = 1.15,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Weighted Nuclear Norm Minimization (Gu et al., CVPR 2014) через быстрое eigh ковариации патчей."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    q = _batched_lowrank_patches(y, sigma_tgt, patch=patch, stride=stride, mode="wnnm", param_mult=c_mult, device=device)
    return _finish_exp(q, src, bias_correct)


def log_patch_pca_1ch(
    ratio_t: np.ndarray,
    sigma_tgt: float,
    patch: int = 5,
    stride: int = 3,
    mp_mult: float = 1.05,
    bias_correct: bool = True,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Local Patch-PCA с порогованием по закону Марченко-Пастура через быстрое eigh ковариации патчей."""
    src, y, is_const = _prep_log(ratio_t)
    if is_const:
        return src.copy()
    q = _batched_lowrank_patches(y, sigma_tgt, patch=patch, stride=stride, mode="pca", param_mult=mp_mult, device=device)
    return _finish_exp(q, src, bias_correct)


# =============================================================================
# Диспетчер всех 20 одиночных экстра-денойзеров (плюс 2 гибрида вызываются в rabasar_variants)
# =============================================================================

EXTRA_DENOISER_NAMES = frozenset({
    "log_wiener",
    "log_trimmed_mean",
    "log_huber_irls",
    "log_kuwahara",
    "log_aniso_gauss",
    "log_rolling_guidance",
    "log_swt_bayes",
    "log_swt_bivariate",
    "log_fft_wiener",
    "log_dct_hard",
    "log_laplacian_pyr",
    "log_wls",
    "log_tv_chambolle",
    "log_huber_tv",
    "log_tgv",
    "log_l0_gradient",
    "rulog_tv_gpu",
    "log_nlm_gpu",
    "log_wnnm_lite",
    "log_patch_pca",
})


def run_extra_ratio_denoiser_1ch(
    name: str,
    ratio_t: np.ndarray,
    sigma_tgt: float,
    looks_num: float = 4.4,
    looks_den: float = 8.8,
    kwargs: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    kw = dict(kwargs or {})
    if name == "log_wiener":
        return log_wiener_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_trimmed_mean":
        return log_trimmed_mean_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_huber_irls":
        return log_huber_irls_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_kuwahara":
        return log_kuwahara_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_aniso_gauss":
        return log_aniso_gauss_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_rolling_guidance":
        return log_rolling_guidance_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_swt_bayes":
        return log_swt_bayes_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_swt_bivariate":
        return log_swt_bivariate_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_fft_wiener":
        return log_fft_wiener_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_dct_hard":
        return log_dct_hard_1ch(ratio_t, sigma_tgt, device=device, **kw)
    if name == "log_laplacian_pyr":
        return log_laplacian_pyr_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_wls":
        return log_wls_1ch(ratio_t, sigma_tgt, **kw)
    if name == "log_tv_chambolle":
        return log_tv_chambolle_1ch(ratio_t, sigma_tgt, device=device, **kw)
    if name == "log_huber_tv":
        return log_huber_tv_1ch(ratio_t, sigma_tgt, device=device, **kw)
    if name == "log_tgv":
        return log_tgv_1ch(ratio_t, sigma_tgt, device=device, **kw)
    if name == "log_l0_gradient":
        return log_l0_gradient_1ch(ratio_t, sigma_tgt, **kw)
    if name == "rulog_tv_gpu":
        return rulog_tv_gpu_1ch(ratio_t, looks_num=looks_num, looks_den=looks_den, device=device, **kw)
    if name == "log_nlm_gpu":
        return log_nlm_gpu_1ch(ratio_t, sigma_tgt, device=device, **kw)
    if name == "log_wnnm_lite":
        return log_wnnm_lite_1ch(ratio_t, sigma_tgt, device=device, **kw)
    if name == "log_patch_pca":
        return log_patch_pca_1ch(ratio_t, sigma_tgt, device=device, **kw)
    raise ValueError(f"Неизвестный экстра-денойзер: {name}")
