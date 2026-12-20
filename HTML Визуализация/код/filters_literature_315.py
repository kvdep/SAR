# -*- coding: utf-8 -*-
"""Новые алгоритмы подавления спекла SAR и переносимые методы общего расшумления,
отобранные и верифицированные по полным текстам корпуса из 315 научных статей (2012–2026):

36. sd_nagao    — Stochastic Distances Filter (Gamma Hellinger/KL chi^2 на окнах Нагао-Мацуямы, arxiv:1308.6487 / 1207.0704)
37. gli_rtde    — Gray-Level-Indicator Regularized 2nd-Order Telegraph Diffusion PDE (arxiv:1908.01147)
38. aitv_sar    — Weighted Anisotropic-Isotropic TV (||grad u||_1 - alpha||grad u||_{2,1}, ADMM FFT, arxiv:2307.00439)
39. cf_nls_yj   — Closed-Form Nonlocal Weighted Lasso (Log-Yeo-Johnson + Marchenko-Pastur, arxiv:2608.15028)
40. gr2r_gamma  — Generalized Recorrupted-to-Recorrupted Beta-Split Self-Supervised NAFNet (arxiv:2412.04648)
41. rpn_trigamma — Physics-Guided Self-Supervised ConvNeXt с целевой дисперсией psi_1(L) (arxiv:2605.24716)
42. rabasar_dl  — RABASAR Temporal Super-Image Ratio + Deep Spatial Prior (arxiv:2207.11111)
"""

from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage, special, stats
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import WEIGHTS_DIR
    from .filter_registry import register_filter, FilterRegistry
    from .filters_suite import device, _dl_tile_starts, estimate_dl_tile_count
except ImportError:
    from config import WEIGHTS_DIR
    from filter_registry import register_filter, FilterRegistry
    from filters_suite import device, _dl_tile_starts, estimate_dl_tile_count


LITERATURE_MODELS: Dict[str, nn.Module] = {}


def _validate_positive_looks(looks: float, name: str = "looks") -> float:
    val = float(looks)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} должен быть конечным числом > 0, получено: {looks!r}")
    return val


def _get_lit_model(name: str, strict: bool = False) -> Optional[nn.Module]:
    """Ленивая загрузка весов нейросетей, добавленных по результатам анализа 315 статей."""
    if name in LITERATURE_MODELS:
        return LITERATURE_MODELS[name]

    try:
        from models import SAR_NAFNet, SAR_RPN_ConvNeXt
    except ImportError:
        from .models import SAR_NAFNet, SAR_RPN_ConvNeXt

    model: Optional[nn.Module] = None
    expected_path = ""
    if name == "gr2r_gamma":
        expected_path = os.path.join(WEIGHTS_DIR, "sar_nafnet_gr2r.pth")
        if os.path.exists(expected_path):
            m = SAR_NAFNet(in_channels=1, width=24).to(device)
            m.load_state_dict(torch.load(expected_path, map_location=device, weights_only=True))
            model = m.eval()
    elif name == "rpn_trigamma":
        expected_path = os.path.join(WEIGHTS_DIR, "sar_rpn_trigamma.pth")
        if os.path.exists(expected_path):
            m = SAR_RPN_ConvNeXt(in_channels=1, dim=64, depth=3).to(device)
            m.load_state_dict(torch.load(expected_path, map_location=device, weights_only=True))
            model = m.eval()

    if model is not None:
        LITERATURE_MODELS[name] = model
    elif strict and expected_path:
        raise FileNotFoundError(f"Веса модели '{name}' не найдены: {expected_path}")
    return model


# -----------------------------------------------------------------------------
# 36. STOCHASTIC DISTANCES FILTER (GAMMA HELLINGER / KL, NAGAO-MATSUYAMA)
# -----------------------------------------------------------------------------

def _nagao_matsuyama_kernels(win: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Строит 9 масок (центр + 8 направленных субокон) размера win x win (5 или 7)."""
    win = int(win)
    if win not in (5, 7):
        win = 5 if win < 6 else 7
    masks = np.zeros((9, win, win), dtype=np.float32)
    c = win // 2
    masks[0, c - 1 : c + 2, c - 1 : c + 2] = 1.0  # центральный блок 3x3 (m = 9)

    if win == 5:
        # 8 стандартных направленных 7-пиксельных пятиугольников в окне 5x5
        coords_list = [
            [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3), (2, 2)],              # N
            [(4, 1), (4, 2), (4, 3), (3, 1), (3, 2), (3, 3), (2, 2)],              # S
            [(1, 0), (2, 0), (3, 0), (1, 1), (2, 1), (3, 1), (2, 2)],              # W
            [(1, 4), (2, 4), (3, 4), (1, 3), (2, 3), (3, 3), (2, 2)],              # E
            [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2)],              # NW
            [(0, 4), (0, 3), (1, 4), (1, 3), (1, 2), (2, 3), (2, 2)],              # NE
            [(4, 0), (4, 1), (3, 0), (3, 1), (3, 2), (2, 1), (2, 2)],              # SW
            [(4, 4), (4, 3), (3, 4), (3, 3), (3, 2), (2, 3), (2, 2)],              # SE
        ]
    else:
        # Расширенные направленные 7x7 субокна (n = 12)
        coords_list = [
            [(0, j) for j in range(2, 5)] + [(1, j) for j in range(1, 6)] + [(2, j) for j in range(2, 5)] + [(3, 3)],
            [(6, j) for j in range(2, 5)] + [(5, j) for j in range(1, 6)] + [(4, j) for j in range(2, 5)] + [(3, 3)],
            [(i, 0) for i in range(2, 5)] + [(i, 1) for i in range(1, 6)] + [(i, 2) for i in range(2, 5)] + [(3, 3)],
            [(i, 6) for i in range(2, 5)] + [(i, 5) for i in range(1, 6)] + [(i, 4) for i in range(2, 5)] + [(3, 3)],
            [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (2, 3), (3, 2), (3, 3)],
            [(0, 6), (0, 5), (0, 4), (1, 6), (1, 5), (1, 4), (2, 6), (2, 5), (2, 4), (2, 3), (3, 4), (3, 3)],
            [(6, 0), (6, 1), (6, 2), (5, 0), (5, 1), (5, 2), (4, 0), (4, 1), (4, 2), (4, 3), (3, 2), (3, 3)],
            [(6, 6), (6, 5), (6, 4), (5, 6), (5, 5), (5, 4), (4, 6), (4, 5), (4, 4), (4, 3), (3, 4), (3, 3)],
        ]

    for idx, coords in enumerate(coords_list, start=1):
        for r, col in coords:
            masks[idx, r, col] = 1.0
    counts = masks.sum(axis=(1, 2))
    return masks, counts


def _apply_sd_nagao_1ch(
    img: np.ndarray,
    looks: float = 4.4,
    alpha_sig: float = 0.20,
    dist_type: str = "hellinger",
    win: int = 5,
) -> np.ndarray:
    looks = _validate_positive_looks(looks)
    img_raw = np.asarray(img, dtype=np.float32)
    img_f = np.maximum(np.where(np.isfinite(img_raw), img_raw, 1e-8), 1e-8)
    alpha_sig = float(np.clip(alpha_sig, 1e-3, 0.999))
    win = int(win)
    if win not in (5, 7):
        win = 5 if win < 6 else 7

    masks, counts = _nagao_matsuyama_kernels(win)
    m_size = float(counts[0])
    n_size = float(counts[1])
    pad = win // 2

    # Поправка Шидака для 8 множественных критериев согласия chi^2_1
    eta_per_test = 1.0 - (1.0 - alpha_sig) ** (1.0 / 8.0)
    crit_val = float(stats.chi2.ppf(1.0 - eta_per_test, df=1))

    with torch.inference_mode():
        t_img = torch.from_numpy(img_f).to(device).unsqueeze(0).unsqueeze(0)
        pad_mode = "reflect" if min(img_f.shape) > pad else "replicate"
        t_pad = F.pad(t_img, (pad, pad, pad, pad), mode=pad_mode)
        norm_kernels = torch.from_numpy(masks / counts[:, None, None]).to(device).unsqueeze(1)
        means = F.conv2d(t_pad, norm_kernels).squeeze(0).clamp(min=1e-8)  # (9, H, W)

        lam1 = means[0:1]   # (1, H, W)
        lami = means[1:]    # (8, H, W)

        if str(dist_type).lower() == "kl":
            s_stat = ((2.0 * m_size * n_size) / (m_size + n_size)) * looks * (
                (lam1 * lam1 + lami * lami) / (2.0 * lam1 * lami) - 1.0
            )
        else:
            # Безопасная от переполнения float32 форма при больших looks (вместо 2^L / (lam1+lami)^L):
            # [2 * sqrt(lam1 * lami) / (lam1 + lami)] in (0, 1] -> .pow(looks) никогда не даёт Inf/NaN.
            geom_arith = (2.0 * torch.sqrt(lam1 * lami) / (lam1 + lami)).clamp(0.0, 1.0)
            ratio_term = geom_arith.pow(looks)
            s_stat = ((8.0 * m_size * n_size) / (m_size + n_size)) * (1.0 - ratio_term)

        accepted = (s_stat <= crit_val).to(torch.float32)  # (8, H, W)
        weight_c = torch.full_like(lam1, m_size)
        weight_i = accepted * n_size
        num = lam1 * weight_c + (lami * weight_i).sum(dim=0, keepdim=True)
        den = weight_c + weight_i.sum(dim=0, keepdim=True)
        out = (num / torch.clamp(den, min=1e-8)).squeeze(0).squeeze(0).cpu().numpy()

    return np.maximum(out.reshape(img_f.shape), 1e-8).astype(np.float32)


@register_filter(
    filter_id="sd_nagao",
    name="36. Stochastic Distances Nagao-Matsuyama (Gamma Hellinger/KL)",
    category="spatial",
    default_kwargs={"looks": 4.4, "alpha_sig": 0.20, "dist_type": "hellinger", "win": 5},
    is_gpu=True,
    description="Критерий согласия chi^2 по стохастическим расхождениям (Хеллингер/KL) в 8 субокнах Нагао-Мацуямы с поправкой Шидака (Torres et al., arxiv:1207.0704 / 1308.6487).",
    last_modified="2026-12-09",
)
def filter_sd_nagao(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    alpha_sig: float = 0.20,
    dist_type: str = "hellinger",
    win: int = 5,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        _apply_sd_nagao_1ch(vv, looks=looks, alpha_sig=alpha_sig, dist_type=dist_type, win=win),
        _apply_sd_nagao_1ch(vh, looks=looks, alpha_sig=alpha_sig, dist_type=dist_type, win=win),
    )


# -----------------------------------------------------------------------------
# 37. GLI-RTDE: 2ND-ORDER HYPERBOLIC TELEGRAPH DIFFUSION PDE
# -----------------------------------------------------------------------------

def _apply_gli_rtde_1ch(
    img: np.ndarray,
    n_iter: int = 20,
    dt: float = 0.20,
    gamma_damp: float = 3.0,
    nu: float = 1.5,
    edge_k: float = 0.15,
) -> np.ndarray:
    img_f = np.maximum(np.asarray(img, dtype=np.float32), 1e-8)
    n_iter = max(1, int(n_iter))
    dt = max(float(dt), 1e-3)
    gamma_damp = max(float(gamma_damp), 0.0)
    nu = max(float(nu), 0.5)
    edge_k = max(float(edge_k), 1e-4)

    scale = max(float(np.median(img_f)), float(np.mean(img_f)) * 0.5, 1e-6)
    with torch.inference_mode():
        u_curr = torch.from_numpy(img_f / scale).to(device).unsqueeze(0).unsqueeze(0)
        u_prev = u_curr.clone()

        # Разделяемое 1D гауссово ядро (sigma = 1.0, окно 5x5) для регуляризации I_xi
        r = 2
        xs = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        g1 = torch.exp(-0.5 * (xs ** 2))
        g1 = g1 / g1.sum()
        g_h = g1.view(1, 1, 1, 5)
        g_v = g1.view(1, 1, 5, 1)

        k2 = edge_k * edge_k
        denom_t = 1.0 + gamma_damp * dt
        c_curr = 2.0 + gamma_damp * dt
        dt2 = dt * dt

        h_img, w_img = img_f.shape
        pad_m = "reflect" if min(h_img, w_img) > 2 else "replicate"

        for _ in range(n_iter):
            u_blur = F.conv2d(F.pad(u_curr, (2, 2, 0, 0), mode=pad_m), g_h)
            u_blur = F.conv2d(F.pad(u_blur, (0, 0, 2, 2), mode=pad_m), g_v)
            u_abs = torch.clamp(u_blur.abs(), min=1e-6)
            m_xi = torch.clamp(2.0 * u_abs.mean(), min=0.5)

            # Относительный краевой детектор |grad I_xi| / I_xi с индикатором яркости (масштабно-инвариантно)
            u_p = F.pad(u_blur, (1, 1, 1, 1), mode="replicate")
            gx_b = 0.5 * (u_p[:, :, 1:-1, 2:] - u_p[:, :, 1:-1, :-2])
            gy_b = 0.5 * (u_p[:, :, 2:, 1:-1] - u_p[:, :, :-2, 1:-1])
            rel_grad_sq = (gx_b * gx_b + gy_b * gy_b) / (u_abs * u_abs + 1e-4)

            gli = (2.0 * (u_abs ** nu)) / ((m_xi ** nu) + (u_abs ** nu) + 1e-8)
            diff_g = torch.clamp(gli / (1.0 + rel_grad_sq / max(k2, 1e-4)), min=0.0, max=1.0)

            # Симметричная дивергенция div(g * grad I) с краевыми условиями Неймана
            uc_p = F.pad(u_curr, (1, 1, 1, 1), mode="replicate")
            g_p = F.pad(diff_g, (1, 1, 1, 1), mode="replicate")

            g_east = 0.5 * (diff_g + g_p[:, :, 1:-1, 2:])
            g_west = 0.5 * (diff_g + g_p[:, :, 1:-1, :-2])
            g_south = 0.5 * (diff_g + g_p[:, :, 2:, 1:-1])
            g_north = 0.5 * (diff_g + g_p[:, :, :-2, 1:-1])

            div_flux = (
                g_east * (uc_p[:, :, 1:-1, 2:] - u_curr)
                + g_west * (uc_p[:, :, 1:-1, :-2] - u_curr)
                + g_south * (uc_p[:, :, 2:, 1:-1] - u_curr)
                + g_north * (uc_p[:, :, :-2, 1:-1] - u_curr)
            )
            u_next = (c_curr * u_curr - u_prev + dt2 * div_flux) / denom_t
            u_next = torch.clamp(u_next, min=1e-7)
            u_prev, u_curr = u_curr, u_next

        out = (u_curr * scale).squeeze(0).squeeze(0).cpu().numpy()
    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="gli_rtde",
    name="37. GLI-RTDE: 2nd-Order Telegraph Diffusion PDE",
    category="variational",
    default_kwargs={"n_iter": 20, "dt": 0.20, "gamma_damp": 3.0, "nu": 1.5, "edge_k": 0.15},
    is_gpu=True,
    description="Гиперболическое телеграфное УЧП 2-го порядка с регуляризованным индикатором яркости (Gray-Level Indicator, arxiv:1908.01147).",
    last_modified="2026-12-09",
)
def filter_gli_rtde(
    vv: np.ndarray,
    vh: np.ndarray,
    n_iter: int = 20,
    dt: float = 0.20,
    gamma_damp: float = 3.0,
    nu: float = 1.5,
    edge_k: float = 0.15,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        _apply_gli_rtde_1ch(vv, n_iter=n_iter, dt=dt, gamma_damp=gamma_damp, nu=nu, edge_k=edge_k),
        _apply_gli_rtde_1ch(vh, n_iter=n_iter, dt=dt, gamma_damp=gamma_damp, nu=nu, edge_k=edge_k),
    )


# -----------------------------------------------------------------------------
# 38. AITV-SAR: WEIGHTED ANISOTROPIC-ISOTROPIC TV (L1 - ALPHA * L2, ADMM)
# -----------------------------------------------------------------------------

def _prox_l1_minus_alpha_l2(x1: torch.Tensor, x2: torch.Tensor, alpha: float, lam: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Точный аналитический проксимальный оператор для lam*(||w||_1 - alpha*||w||_2) (Lemma 1, arxiv:2307.00439)."""
    ax1 = x1.abs()
    ax2 = x2.abs()
    max_ax = torch.maximum(ax1, ax2)

    # Случай 1: max(|x_1|, |x_2|) > lam -> мягкий порог + масштабирование l2
    xi1 = torch.sign(x1) * torch.clamp(ax1 - lam, min=0.0)
    xi2 = torch.sign(x2) * torch.clamp(ax2 - lam, min=0.0)
    xi_norm = torch.sqrt(xi1 * xi1 + xi2 * xi2 + 1e-16)
    scale1 = (xi_norm + alpha * lam) / xi_norm
    w1_c1 = xi1 * scale1
    w2_c1 = xi2 * scale1

    # Случай 2: (1 - alpha)*lam < max(|x|) <= lam -> 1-разреженное решение по большей координате
    thresh_low = (1.0 - alpha) * lam
    sel1 = ax1 >= ax2
    shrink_max = torch.clamp(max_ax + (alpha - 1.0) * lam, min=0.0)
    w1_c2 = torch.where(sel1, torch.sign(x1) * shrink_max, torch.zeros_like(x1))
    w2_c2 = torch.where(~sel1, torch.sign(x2) * shrink_max, torch.zeros_like(x2))

    cond1 = max_ax > lam
    cond2 = (max_ax > thresh_low) & (~cond1)
    w1 = torch.where(cond1, w1_c1, torch.where(cond2, w1_c2, torch.zeros_like(x1)))
    w2 = torch.where(cond1, w2_c1, torch.where(cond2, w2_c2, torch.zeros_like(x2)))
    return w1, w2


def _apply_aitv_sar_1ch(
    img: np.ndarray,
    lambda_tv: float = 0.35,
    alpha_ai: float = 0.30,
    n_admm: int = 12,
    looks: float = 4.4,
) -> np.ndarray:
    """AITV-SAR (arxiv:2307.00439) в лог-пространстве Фишера-Типпетта с отражёнными границами (DCT/Mirror-FFT).

    Исправления (2026-12-09):
    1. Граничные условия Неймана через 2x2 симметричное зеркалирование (Mirror-FFT, аналог DCT-II)
       вместо периодического `torch.roll` + `rfft2` на исходном кадре HxW — полностью устраняет
       граничную утечку левого края на правый (WrapLeak -> 0.0000).
    2. Корректный множитель данных Фишера-Типпетта `lam_data = looks / lambda_tv` (вместо sqrt(looks))
       и центрирование лог-интенсивности со стабилизацией шага штрафа `beta` до 16.0 и сохранением
       глобального среднего для исключения отрицательного смещения (`GamBias_dB ~ 0.0 дБ`).
    """
    img_f = np.maximum(np.asarray(img, dtype=np.float32), 1e-8)
    lambda_tv = max(float(lambda_tv), 1e-4)
    alpha_ai = float(np.clip(alpha_ai, 0.0, 0.99))
    n_admm = max(1, int(n_admm))
    looks = max(float(looks), 0.2)

    lam_data = looks / max(lambda_tv, 1e-4)
    h_img, w_img = img_f.shape
    h2, w2 = 2 * h_img, 2 * w_img

    with torch.inference_mode():
        f_int = torch.from_numpy(img_f).to(device)
        mean_f = max(float(f_int.mean().item()), 1e-8)
        f_norm = f_int / mean_f
        log_f = torch.log(torch.clamp(f_norm, min=1e-8))

        u = log_f.clone()
        v = log_f.clone()
        wx = torch.zeros_like(u)
        wy = torch.zeros_like(u)
        y_dual = torch.zeros_like(u)
        zx = torch.zeros_like(u)
        zy = torch.zeros_like(u)

        # Спектр (1 - Laplacian) на симметрично отражённом поле 2H x 2W реализует точные граничные условия Неймана
        fy = torch.fft.fftfreq(h2, device=device).view(h2, 1)
        fx = torch.fft.rfftfreq(w2, device=device).view(1, w2 // 2 + 1)
        lap_eig = 4.0 * (torch.sin(math.pi * fy) ** 2 + torch.sin(math.pi * fx) ** 2)
        fft_denom = 1.0 + lap_eig

        beta = 0.25
        sigma_acc = 1.25

        for _ in range(n_admm):
            # 1) u-подзадача через БПФ на зеркальной сетке (Неймановские конечные разности)
            rx = wx - zx / beta
            ry = wy - zy / beta
            div_r = torch.zeros_like(u)
            if w_img > 1:
                div_r[:, 0] += rx[:, 0]
                if w_img > 2:
                    div_r[:, 1:-1] += rx[:, 1:-1] - rx[:, :-2]
                div_r[:, -1] += -rx[:, -2]
            if h_img > 1:
                div_r[0, :] += ry[0, :]
                if h_img > 2:
                    div_r[1:-1, :] += ry[1:-1, :] - ry[:-2, :]
                div_r[-1, :] += -ry[-2, :]

            rhs = v - y_dual / beta - div_r
            rhs_w = torch.cat([rhs, torch.flip(rhs, dims=[1])], dim=1)
            rhs_mir = torch.cat([rhs_w, torch.flip(rhs_w, dims=[0])], dim=0)
            u_mir = torch.fft.irfft2(torch.fft.rfft2(rhs_mir) / fft_denom, s=(h2, w2))
            u = u_mir[:h_img, :w_img]

            # 2) v-подзадача (Фишер-Типпетт): lam_data*(v + f_norm*exp(-v)) + (beta/2)*(v - target)^2
            target = u + y_dual / beta
            for _newton in range(4):
                exp_neg = torch.exp(torch.clamp(log_f - v, min=-12.0, max=12.0))
                grad = lam_data * (1.0 - exp_neg) + beta * (v - target)
                hess = lam_data * exp_neg + beta
                v = torch.clamp(v - grad / torch.clamp(hess, min=1e-6), min=-14.0, max=8.0)

            # 3) w-подзадача (замкнутый прокс l1 - alpha*l2, Lemma 1) с нулевыми потоками на границе
            ux = torch.zeros_like(u)
            uy = torch.zeros_like(u)
            if w_img > 1:
                ux[:, :-1] = u[:, 1:] - u[:, :-1]
            if h_img > 1:
                uy[:-1, :] = u[1:, :] - u[:-1, :]
            wx, wy = _prox_l1_minus_alpha_l2(ux + zx / beta, uy + zy / beta, alpha_ai, 1.0 / beta)
            if w_img > 1:
                wx[:, -1] = 0.0
            if h_img > 1:
                wy[-1, :] = 0.0

            y_dual = y_dual + beta * (u - v)
            zx = zx + beta * (ux - wx)
            zy = zy + beta * (uy - wy)
            beta = min(beta * sigma_acc, 16.0)

        out = torch.exp(torch.clamp(v, min=-14.0, max=8.0)) * mean_f
        out_mean = max(float(out.mean().item()), 1e-12)
        out = (out * (mean_f / out_mean)).cpu().numpy()
    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="aitv_sar",
    name="38. AITV-SAR: Anisotropic-Isotropic TV (L1 - alpha*L2, ADMM)",
    category="variational",
    default_kwargs={"lambda_tv": 0.35, "alpha_ai": 0.30, "n_admm": 12, "looks": 4.4},
    is_gpu=True,
    description="Взвешенная анизотропно-изотропная TV (||grad u||_1 - alpha*||grad u||_{2,1}) в лог-пространстве Фишера-Типпетта через БПФ-ADMM (arxiv:2307.00439).",
    last_modified="2026-12-09",
)
def filter_aitv_sar(
    vv: np.ndarray,
    vh: np.ndarray,
    lambda_tv: float = 0.35,
    alpha_ai: float = 0.30,
    n_admm: int = 12,
    looks: float = 4.4,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        _apply_aitv_sar_1ch(vv, lambda_tv=lambda_tv, alpha_ai=alpha_ai, n_admm=n_admm, looks=looks),
        _apply_aitv_sar_1ch(vh, lambda_tv=lambda_tv, alpha_ai=alpha_ai, n_admm=n_admm, looks=looks),
    )


# -----------------------------------------------------------------------------
# 39. CF-NLS-YJ: CLOSED-FORM NONLOCAL WEIGHTED LASSO (LOG-YEO-JOHNSON + MP)
# -----------------------------------------------------------------------------

def _yeo_johnson_lambda(looks: float) -> float:
    """Интерполирует оффлайн-калиброванный параметр lambda*(L) (arxiv:2608.15028)."""
    knots_l = np.array([1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float64)
    knots_lam = np.array([1.51, 1.48, 1.46, 1.43, 1.41], dtype=np.float64)
    return float(np.interp(math.log2(max(looks, 1.0)), np.log2(knots_l), knots_lam))


def _yeo_johnson_fwd(z: torch.Tensor, lam: float) -> torch.Tensor:
    pos = z >= 0
    if abs(lam) < 1e-6:
        pos_v = torch.log1p(torch.clamp(z, min=0.0))
    else:
        pos_v = (torch.pow(torch.clamp(z, min=0.0) + 1.0, lam) - 1.0) / lam
    if abs(2.0 - lam) < 1e-6:
        neg_v = -torch.log1p(torch.clamp(-z, min=0.0))
    else:
        neg_v = -(torch.pow(1.0 + torch.clamp(-z, min=0.0), 2.0 - lam) - 1.0) / (2.0 - lam)
    return torch.where(pos, pos_v, neg_v)


def _yeo_johnson_inv(q: torch.Tensor, lam: float) -> torch.Tensor:
    pos = q >= 0
    if abs(lam) < 1e-6:
        pos_v = torch.expm1(torch.clamp(q, min=0.0, max=12.0))
    else:
        inner_p = torch.clamp(lam * torch.clamp(q, min=0.0) + 1.0, min=1e-6)
        pos_v = torch.pow(inner_p, 1.0 / lam) - 1.0
    if abs(2.0 - lam) < 1e-6:
        neg_v = 1.0 - torch.exp(-torch.clamp(q, max=0.0, min=-12.0))
    else:
        inner_n = torch.clamp(1.0 - (2.0 - lam) * torch.clamp(q, max=0.0), min=1e-6)
        neg_v = 1.0 - torch.pow(inner_n, 1.0 / (2.0 - lam))
    return torch.where(pos, pos_v, neg_v)


def _apply_cf_nls_yj_1ch(
    img: np.ndarray,
    looks: float = 4.4,
    n_iter: int = 3,
    patch_size: int = 7,
    radius: int = 8,
    k_sim: int = 16,
) -> np.ndarray:
    looks = _validate_positive_looks(looks)
    img_raw = np.asarray(img, dtype=np.float32)
    img_f = np.maximum(np.where(np.isfinite(img_raw), img_raw, 1e-8), 1e-8)
    h_img, w_img = img_f.shape
    if min(h_img, w_img) < 3:
        return img_f.copy()
    n_iter = max(1, int(n_iter))
    p = max(3, min(int(patch_size), min(h_img, w_img)))
    if p % 2 == 0 and p > 3:
        p -= 1
    r = max(1, min(int(radius), min(h_img, w_img) - 1))

    # Таблица смещений поиска внутри квадрата [-r, r]^2 (шаг 2 при большом окне для быстродействия)
    step_s = 1 if r <= 6 else 2
    offsets = [(dy, dx) for dy in range(-r, r + 1, step_s) for dx in range(-r, r + 1, step_s)]
    if (0, 0) not in offsets:
        offsets.insert(0, (0, 0))

    max_patches_h = max(1, h_img - p + 1)
    max_patches_w = max(1, w_img - p + 1)
    k_eff = max(2, min(int(k_sim), len(offsets)))
    lam_yj = _yeo_johnson_lambda(looks)

    gamma_mp = (p * p) / float(k_eff)
    if looks <= 1.1:
        c_mp = 1.5
    else:
        a_l = 0.3497 + 0.0580 * math.log2(looks)
        b_l = 0.5580 - 0.2520 * math.log2(looks)
        c_mp = max(0.3, a_l * (1.0 + math.sqrt(gamma_mp)) + b_l)

    with torch.inference_mode():
        y_lin = torch.from_numpy(img_f).to(device)
        mean_y = max(float(y_lin.mean().item()), 1e-8)
        # Масштабно-эквивариантная нормировка на mean_y до log/exp исключает клиппинг exp(8) на больших масштабах
        y_norm = torch.clamp(y_lin / mean_y, min=1e-8)
        z_log = torch.log(y_norm)
        z_shift = float(z_log.median().item())
        y_tr = _yeo_johnson_fwd(z_log - z_shift, lam_yj)

        # Оценка базового шума sigma_0 в YJ-области: сочетание MAD Хаара и теоретического Fisher-Tippett пола psi_1(L)
        hh = 0.5 * (y_tr[1:, 1:] - y_tr[1:, :-1] - y_tr[:-1, 1:] + y_tr[:-1, :-1])
        sigma_hh = float(torch.median(hh.abs()).item() / 0.67449) if hh.numel() > 0 else 0.0
        sigma_ft = math.sqrt(float(special.polygamma(1, looks)))
        sigma_0 = max(sigma_hh, 0.90 * sigma_ft, 1e-4)
        sigma_min = 0.35 * sigma_0
        sigma0_sq = sigma_0 * sigma_0

        x_hat = y_tr.clone()
        stride_ref = 1 if min(h_img, w_img) <= 96 else max(2, p // 2)
        ref_ys = torch.arange(0, max_patches_h, stride_ref, device=device)
        ref_xs = torch.arange(0, max_patches_w, stride_ref, device=device)
        if ref_ys[-1].item() != max_patches_h - 1:
            ref_ys = torch.cat([ref_ys, torch.tensor([max_patches_h - 1], device=device)])
        if ref_xs[-1].item() != max_patches_w - 1:
            ref_xs = torch.cat([ref_xs, torch.tensor([max_patches_w - 1], device=device)])

        gy, gx = torch.meshgrid(ref_ys, ref_xs, indexing="ij")
        ref_r = gy.reshape(-1)
        ref_c = gx.reshape(-1)
        n_refs = ref_r.numel()

        # Индексы p x p внутри изображения для каждого сдвига
        py = torch.arange(p, device=device).view(1, p, 1)
        px = torch.arange(p, device=device).view(1, 1, p)

        # Предвычисляем точные диапазоны отсчётов с отражёнными границами (исключает wrap-around от torch.roll)
        pad_mode = "reflect" if min(h_img, w_img) > r else "replicate"

        topk_offsets = None
        for it in range(n_iter):
            # 1) Обновление нелокального соответствия каждые 2 итерации без циклической склейки краёв
            if it % 2 == 0 or topk_offsets is None:
                x4 = x_hat.unsqueeze(0).unsqueeze(0)
                x4_pad = F.pad(x4, (r, r, r, r), mode=pad_mode)
                dist_list = []
                for dy, dx in offsets:
                    shifted = x4_pad[:, :, r + dy : r + dy + h_img, r + dx : r + dx + w_img]
                    diff_sq = (x4 - shifted) ** 2
                    p_mse = F.avg_pool2d(diff_sq, kernel_size=p, stride=1).squeeze(0).squeeze(0)
                    dist_list.append(p_mse[ref_r, ref_c])
                dist_mat = torch.stack(dist_list, dim=1)  # (n_refs, n_offsets)
                _, topk_idx = torch.topk(dist_mat, k=k_eff, dim=1, largest=False)
                off_tensor = torch.tensor(offsets, device=device, dtype=torch.long)  # (n_offsets, 2)
                topk_offsets = off_tensor[topk_idx]  # (n_refs, k_eff, 2)

            accum = torch.zeros_like(y_tr)
            weight = torch.zeros_like(y_tr)

            # Батчевая реконструкция групп патчей (экономия VRAM)
            batch_g = 2048
            d_dim = float(p * p)
            mp_aspect_factor = 0.85 * (1.0 + math.sqrt(d_dim / float(k_eff)))
            for s_idx in range(0, n_refs, batch_g):
                e_idx = min(s_idx + batch_g, n_refs)
                br = ref_r[s_idx:e_idx]
                bc = ref_c[s_idx:e_idx]
                boff = topk_offsets[s_idx:e_idx]  # (B, K, 2)

                # Координаты верхнего левого угла без циклических перебросов
                cand_r = torch.clamp(br.unsqueeze(1) + boff[:, :, 0], 0, max_patches_h - 1)  # (B, K)
                cand_c = torch.clamp(bc.unsqueeze(1) + boff[:, :, 1], 0, max_patches_w - 1)  # (B, K)

                rr = (cand_r.view(-1, 1, 1) + py).clamp(0, h_img - 1)
                cc = (cand_c.view(-1, 1, 1) + px).clamp(0, w_img - 1)
                Y = y_tr[rr, cc].view(e_idx - s_idx, k_eff, p * p).transpose(1, 2)        # (B, d, K)
                X_cur = x_hat[rr, cc].view(e_idx - s_idx, k_eff, p * p).transpose(1, 2)    # (B, d, K)

                # Попатчевая оценка остаточного шума sigma_hat_k (строго clamp(min=0), без .abs()!)
                resid_mse = torch.mean((Y - X_cur) ** 2, dim=1)  # (B, K)
                sigma_tilde = torch.sqrt(torch.clamp(sigma0_sq - resid_mse, min=0.0))
                sigma_k = torch.clamp(c_mp * sigma_tilde, min=sigma_min)  # (B, K)

                y_bar = Y.mean(dim=2, keepdim=True)  # (B, d, 1)
                Y_c = Y - y_bar                      # (B, d, K)

                gram = torch.bmm(Y_c.transpose(1, 2), Y_c)  # (B, K, K)
                evals, evecs = torch.linalg.eigh(gram)
                evals = torch.clamp(evals, min=0.0)
                S_vals = torch.sqrt(evals)  # (B, K), возрастает

                s_ref = torch.maximum(sigma_tilde[:, 0:1], torch.full_like(sigma_tilde[:, 0:1], sigma_min))
                rank_mask = S_vals > (mp_aspect_factor * s_ref * math.sqrt(float(k_eff)))
                inv_S = torch.where(S_vals > 1e-6, 1.0 / (S_vals + 1e-12), torch.zeros_like(S_vals))

                Vt = evecs.transpose(1, 2)                              # (B, K, K)
                B_coef = S_vals.unsqueeze(2) * Vt                       # (B, K, K)
                thresh = ((sigma_k.unsqueeze(1) ** 2) * (math.sqrt(d_dim) + math.sqrt(float(k_eff)))) * inv_S.unsqueeze(2)
                alpha_hat = torch.sign(B_coef) * torch.clamp(B_coef.abs() - thresh, min=0.0)
                alpha_hat = alpha_hat * rank_mask.unsqueeze(2).to(alpha_hat.dtype)

                D_basis = torch.bmm(Y_c, evecs) * inv_S.unsqueeze(1)    # (B, d, K)
                Y_rec = torch.bmm(D_basis, alpha_hat) + y_bar           # (B, d, K)

                w_patches = (1.0 / torch.clamp(sigma_k, min=1e-6)).unsqueeze(1).expand(-1, p * p, -1)  # (B, d, K)
                rr_b, cc_b = torch.broadcast_tensors(rr, cc)
                rr_flat = rr_b.reshape(-1)
                cc_flat = cc_b.reshape(-1)
                val_flat = (Y_rec * w_patches).transpose(1, 2).reshape(-1)
                w_flat = w_patches.transpose(1, 2).reshape(-1)
                accum.index_put_((rr_flat, cc_flat), val_flat, accumulate=True)
                weight.index_put_((rr_flat, cc_flat), w_flat, accumulate=True)

            x_hat = torch.where(weight > 1e-8, accum / torch.clamp(weight, min=1e-8), x_hat)

        z_rec = _yeo_johnson_inv(x_hat, lam_yj) + z_shift
        x_norm = torch.exp(torch.clamp(z_rec, min=-14.0, max=8.0))
        x_mean = max(float(x_norm.mean().item()), 1e-8)
        out = (x_norm * (mean_y / x_mean)).cpu().numpy()

    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="cf_nls_yj",
    name="39. CF-NLS-YJ: Nonlocal Weighted Lasso Shrinkage (Yeo-Johnson + MP 2026)",
    category="nonlocal",
    default_kwargs={"looks": 4.4, "n_iter": 3, "patch_size": 7, "radius": 8, "k_sim": 16},
    is_gpu=True,
    description="Нелокальное замкнутое взвешенное Lasso-сжатие сингулярных значений в пространстве лог-Йео-Джонсона с калибровкой Марченко-Пастура (arxiv:2608.15028).",
    last_modified="2026-12-09",
)
def filter_cf_nls_yj(
    vv: np.ndarray,
    vh: np.ndarray,
    looks: float = 4.4,
    n_iter: int = 3,
    patch_size: int = 7,
    radius: int = 8,
    k_sim: int = 16,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        _apply_cf_nls_yj_1ch(vv, looks=looks, n_iter=n_iter, patch_size=patch_size, radius=radius, k_sim=k_sim),
        _apply_cf_nls_yj_1ch(vh, looks=looks, n_iter=n_iter, patch_size=patch_size, radius=radius, k_sim=k_sim),
    )


# -----------------------------------------------------------------------------
# 40 & 41. SELF-SUPERVISED PHYSICS DL: GR2R-GAMMA & RPN-TRIGAMMA
# -----------------------------------------------------------------------------

def _run_scale_equivariant_dl_tiled(
    model: Optional[nn.Module],
    img: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    alpha_split: float = 0.0,
    mc_samples: int = 1,
    looks: float = 4.4,
    max_tiles: int = 100000,
    batch_size: int = 16,
) -> np.ndarray:
    """Масштабно-эквивариантный тайловый инференс (деление на среднее без min/p99.5 отсечения)."""
    if model is None:
        raise RuntimeError("Нейросетевая модель не загружена (weights missing).")

    img_raw = np.asarray(img, dtype=np.float32)
    source = np.maximum(np.where(np.isfinite(img_raw), img_raw, 1e-8), 1e-8)
    height, width = source.shape
    looks = _validate_positive_looks(looks)
    patch_size = max(16, min(int(patch_size), 2048))
    overlap = max(0, min(int(overlap), patch_size - 1))
    mc_samples = max(1, int(mc_samples))
    alpha_split = float(np.clip(alpha_split, 0.0, 0.45))

    tile_count = estimate_dl_tile_count(source.shape, patch_size, overlap)
    if tile_count > int(max_tiles):
        raise ValueError(f"Сетка содержит {tile_count} тайлов > {max_tiles}")

    valid_src = source[source > 1e-5]
    scale = max(float(np.mean(valid_src)) if valid_src.size > 0 else float(np.mean(source)), 1e-6)
    norm = source / scale
    pad_h, pad_w = max(0, patch_size - height), max(0, patch_size - width)
    pad_mode = "reflect" if min(height, width) > 1 else "edge"
    padded = np.pad(norm, ((0, pad_h), (0, pad_w)), mode=pad_mode)
    padded_h, padded_w = padded.shape

    y_points = _dl_tile_starts(padded_h, patch_size, overlap)
    x_points = _dl_tile_starts(padded_w, patch_size, overlap)
    coords = [(y, x) for y in y_points for x in x_points]

    pixel_budget = 512 * 512
    tile_pixels = patch_size * patch_size
    effective_batch = 1 if patch_size >= 512 else max(1, min(int(batch_size), max(1, pixel_budget // tile_pixels)))

    accum = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight = np.zeros((padded_h, padded_w), dtype=np.float32)
    hann_1d = np.hanning(patch_size).astype(np.float32)
    hann_2d = np.outer(hann_1d, hann_1d) + np.float32(1e-4)

    target_device = next((p.device for p in model.parameters()), torch.device("cpu"))
    use_amp = (target_device.type == "cuda") and (patch_size >= 64)

    rng = np.random.default_rng(12345)
    with torch.inference_mode():
        for start in range(0, len(coords), effective_batch):
            chunk = coords[start : start + effective_batch]
            batch_np = np.stack(
                [np.ascontiguousarray(padded[y : y + patch_size, x : x + patch_size]) for y, x in chunk],
                axis=0,
            )[:, np.newaxis, :, :]
            tensor = torch.from_numpy(batch_np).to(target_device)

            tile_log_var = torch.var(torch.log(torch.clamp(tensor, min=1e-6)), dim=(-2, -1), keepdim=True)
            if alpha_split > 0.0 and mc_samples > 1 and bool(torch.any(tile_log_var > 1e-6)):
                acc_mc = torch.zeros_like(tensor)
                a_param = max(looks * alpha_split, 1e-3)
                b_param = max(looks * (1.0 - alpha_split), 1e-3)
                for _j in range(mc_samples):
                    omega_np = rng.beta(a_param, b_param, size=batch_np.shape).astype(np.float32)
                    omega_t = torch.from_numpy(omega_np).to(target_device)
                    y1 = torch.where(
                        tile_log_var > 1e-6,
                        torch.clamp(tensor * (1.0 - omega_t) / (1.0 - alpha_split), min=1e-6),
                        tensor,
                    )
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        acc_mc = acc_mc + model(y1).float()
                outputs = (acc_mc / float(mc_samples)).squeeze(1).cpu().numpy()
            else:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(tensor).float().squeeze(1).cpu().numpy()

            for (y, x), out_tile in zip(chunk, outputs):
                accum[y : y + patch_size, x : x + patch_size] += out_tile * hann_2d
                weight[y : y + patch_size, x : x + patch_size] += hann_2d

    result = (accum[:height, :width] / np.maximum(weight[:height, :width], 1e-8)) * scale
    return np.maximum(result, 1e-8).astype(np.float32)


@register_filter(
    filter_id="gr2r_gamma",
    name="40. GR2R-Gamma: Self-Supervised Beta-Split NAFNet (2025)",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32, "alpha_split": 0.25, "mc_samples": 4},
    is_gpu=True,
    description="Самообучаемая NAFNet без чистых эталонов (Beta-разбиение Гамма-спеклов y1/y2 при alpha=0.25 и Монте-Карло усреднение, arxiv:2412.04648).",
    last_modified="2026-12-20",
)
def filter_gr2r_gamma(
    vv: np.ndarray,
    vh: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    alpha_split: float = 0.25,
    mc_samples: int = 4,
    looks: float = 4.4,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    model = _get_lit_model("gr2r_gamma", strict=True)
    max_tiles = kwargs.get("max_tiles", 100000)
    batch_size = kwargs.get("batch_size", 16)
    return (
        _run_scale_equivariant_dl_tiled(model, vv, patch_size=patch_size, overlap=overlap, alpha_split=alpha_split, mc_samples=mc_samples, looks=looks, max_tiles=max_tiles, batch_size=batch_size),
        _run_scale_equivariant_dl_tiled(model, vh, patch_size=patch_size, overlap=overlap, alpha_split=alpha_split, mc_samples=mc_samples, looks=looks, max_tiles=max_tiles, batch_size=batch_size),
    )


@register_filter(
    filter_id="rpn_trigamma",
    name="41. RPN-Trigamma: Physics Self-Supervised ConvNeXt (2026)",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Физически самообучаемая изотропная ConvNeXt в лог-пространстве с целевым смещением и дисперсией тригаммы psi_1(L) (arxiv:2605.24716).",
    last_modified="2026-12-20",
)
def filter_rpn_trigamma(
    vv: np.ndarray,
    vh: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    model = _get_lit_model("rpn_trigamma", strict=True)
    max_tiles = kwargs.get("max_tiles", 100000)
    batch_size = kwargs.get("batch_size", 16)
    return (
        _run_scale_equivariant_dl_tiled(model, vv, patch_size=patch_size, overlap=overlap, alpha_split=0.0, mc_samples=1, max_tiles=max_tiles, batch_size=batch_size),
        _run_scale_equivariant_dl_tiled(model, vh, patch_size=patch_size, overlap=overlap, alpha_split=0.0, mc_samples=1, max_tiles=max_tiles, batch_size=batch_size),
    )


# -----------------------------------------------------------------------------
# 42. RABASAR-DL: TEMPORAL SUPER-IMAGE RATIO + SPATIAL DENOISER (DALSASSO 2022)
# -----------------------------------------------------------------------------

def _apply_rabasar_1ch(
    img: np.ndarray,
    temporal_stack: Optional[np.ndarray],
    temporal_target_index: Optional[int] = None,
    temporal_positions: Optional[list[int]] = None,
    temporal_count: int = 0,
    blend_super: float = 0.25,
    looks: float = 4.4,
) -> np.ndarray:
    """Формирует суперизображение s = mean_k(w_k) строго по валидным датам, очищает отношение tau = w_t / s."""
    looks = _validate_positive_looks(looks)
    img_raw = np.asarray(img, dtype=np.float32)
    img_f = np.maximum(np.where(np.isfinite(img_raw), img_raw, 1e-8), 1e-8)
    if temporal_stack is None or np.ndim(temporal_stack) < 3 or len(temporal_stack) <= 1 or int(temporal_count) == 1:
        # При M == 1 (нет временного стека) выполняем честный односнимочный фоллбэк SD-Nagao
        return _apply_sd_nagao_1ch(img_f, looks=looks, alpha_sig=0.20, dist_type="hellinger", win=5)

    stack_raw = np.asarray(temporal_stack, dtype=np.float32)
    if stack_raw.shape[1:] != img_f.shape:
        from PIL import Image
        aligned = [
            np.array(
                Image.fromarray(fr).resize((img_f.shape[1], img_f.shape[0]), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            for fr in stack_raw
        ]
        stack_raw = np.stack(aligned, axis=0)
    stack = np.maximum(np.where(np.isfinite(stack_raw), stack_raw, 1e-8), 1e-8)
    m_total = len(stack)
    t_idx = int(temporal_target_index) if temporal_target_index is not None else int(
        np.argmin([float(np.mean((frame.astype(np.float64) - img_f.astype(np.float64)) ** 2)) for frame in stack])
    )
    t_idx = max(0, min(t_idx, m_total - 1))

    t_count = int(temporal_count)
    positions = list(range(m_total)) if (temporal_positions is None or len(temporal_positions) != m_total) else list(temporal_positions)
    if 0 < t_count < m_total:
        t_pos = positions[t_idx]
        other_indices = [i for i in range(m_total) if i != t_idx]
        other_indices.sort(key=lambda idx: (abs(positions[idx] - t_pos), positions[idx], idx))
        selected = sorted([t_idx] + other_indices[: t_count - 1])
        stack_used = stack[selected]
    else:
        stack_used = stack

    valid_stack = (stack_used > 1e-5).astype(np.float64)
    target_valid = (img_f > 1e-5)
    valid_cnt = np.sum(valid_stack, axis=0)
    super_img = np.where(
        target_valid & (valid_cnt > 0.0),
        np.sum(stack_used.astype(np.float64) * valid_stack, axis=0) / np.maximum(valid_cnt, 1.0),
        img_f.astype(np.float64),
    ).astype(np.float32)

    blend_super = float(np.clip(blend_super, 0.0, 1.0))
    if blend_super > 0.0:
        super_smooth = _apply_sd_nagao_1ch(super_img, looks=looks * max(1.0, float(np.median(valid_cnt))), alpha_sig=0.20, dist_type="hellinger", win=5)
        super_img = np.where(target_valid, (1.0 - blend_super) * super_img + blend_super * super_smooth, img_f)

    ratio_t = np.where(target_valid, np.clip(img_f / np.maximum(super_img, 1e-8), 1e-3, 1e3), 1.0).astype(np.float32)

    rpn_model = _get_lit_model("rpn_trigamma")
    if rpn_model is not None:
        ratio_denoised = _run_scale_equivariant_dl_tiled(rpn_model, ratio_t, patch_size=256, overlap=32, alpha_split=0.0, mc_samples=1, looks=looks)
    else:
        looks_ratio = looks * len(stack_used) / max(len(stack_used) - 1, 1)
        ratio_denoised = _apply_sd_nagao_1ch(ratio_t, looks=looks_ratio, alpha_sig=0.20, dist_type="hellinger", win=5)

    out = np.where(target_valid, super_img * np.maximum(ratio_denoised, 1e-4), img_f)
    return np.maximum(out, 1e-8).astype(np.float32)


@register_filter(
    filter_id="rabasar_dl",
    name="42. RABASAR-DL: Temporal Super-Image Ratio (Dalsasso 2022)",
    category="multitemp",
    default_kwargs={"temporal_count": 0, "blend_super": 0.25},
    is_gpu=True,
    description="Мультивременной алгоритм RABASAR: супер-изображение s = mean(w_k), фильтрация отношения tau_t = w_t / s и реконструкция s * tau_hat (arxiv:2207.11111).",
    last_modified="2026-12-20",
)
def filter_rabasar_dl(
    vv: np.ndarray,
    vh: np.ndarray,
    temporal_stack_vv: Optional[np.ndarray] = None,
    temporal_stack_vh: Optional[np.ndarray] = None,
    temporal_target_index: Optional[int] = None,
    temporal_positions: Optional[list[int]] = None,
    temporal_count: int = 0,
    blend_super: float = 0.25,
    looks: float = 4.4,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    return (
        _apply_rabasar_1ch(vv, temporal_stack_vv, temporal_target_index=temporal_target_index, temporal_positions=temporal_positions, temporal_count=temporal_count, blend_super=blend_super, looks=looks),
        _apply_rabasar_1ch(vh, temporal_stack_vh, temporal_target_index=temporal_target_index, temporal_positions=temporal_positions, temporal_count=temporal_count, blend_super=blend_super, looks=looks),
    )
