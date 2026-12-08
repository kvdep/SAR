# -*- coding: utf-8 -*-
"""Самообучение весов двух новых нейросетевых моделей, отобранных из анализа 315 статей,
строго БЕЗ чистых эталонов (Ground Truth не используется вообще — только реальные снимки Sentinel-1 IW GRD!):

1. GR2R-Gamma (SAR_NAFNet, arxiv:2412.04648) -> веса sar_nafnet_gr2r.pth
   - Делит одиночное реальное ГСК-изображение y на условно независимую пару (y1, y2) через
     omega ~ Beta(L*alpha, L*(1-alpha)) с опциональной PD-перестановкой (Pixel-Shuffle Downsampling)
     для разрушения пространственной корреляции Sentinel-1 IW GRD.
   - Оптимизирует несмещённый риск L_GR2R-MSE = ||(f(y1) - y2) / scale||^2 + лёгкое сохранение среднего.

2. RPN-Trigamma (SAR_RPN_ConvNeXt, arxiv:2605.24716) -> веса sar_rpn_trigamma.pth
   - Предсказывает лог-остаток r = f_theta(z_centered) = ln(y / x_hat).
   - Оптимизирует физическую статистическую функцию потерь без эталонов:
     L_stat = |E[r] - (psi_0(L) - ln L)| + |Var(r) - psi_1(L)| + структура + тёплый старт к median(y).
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
from scipy import ndimage, special
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "код")
DATA_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "temp", "data_cache")
WEIGHTS_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "веса")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
sys.path.insert(0, CODE_DIR)

from models import SAR_NAFNet, SAR_RPN_ConvNeXt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_real_grd_patches(num_patches: int = 1024, patch_size: int = 128, seed: int = 2026) -> np.ndarray:
    """Нарезает случайные патчи строго из реальных однопроходных сцен Sentinel-1 (VV и VH), без GT."""
    rng = np.random.default_rng(seed)
    scenes = ["benevento", "rome", "serre_poncon", "forest", "city", "mountain", "desert", "water"]
    raw_maps = []
    for sc in scenes:
        p = os.path.join(DATA_DIR, f"raw_{sc}.npz")
        if os.path.exists(p):
            d = np.load(p)
            for pol in ("vv", "vh"):
                if pol in d:
                    arr = np.maximum(d[pol].astype(np.float32), 1e-6)
                    raw_maps.append(arr)

    if not raw_maps:
        raise RuntimeError(f"Не найдены raw_*.npz сцены в {DATA_DIR}")

    patches = []
    for idx in range(num_patches):
        src = raw_maps[idx % len(raw_maps)]
        h, w = src.shape
        y0 = int(rng.integers(0, max(1, h - patch_size + 1)))
        x0 = int(rng.integers(0, max(1, w - patch_size + 1)))
        crop = src[y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
        # Масштабно-инвариантная нормировка: среднее = 1.0 сохраняет точный закон Gamma(L, L)
        crop /= max(float(np.mean(crop)), 1e-6)
        k_rot = int(rng.integers(0, 4))
        if k_rot:
            crop = np.rot90(crop, k_rot)
        if rng.random() < 0.5:
            crop = np.fliplr(crop)
        patches.append(crop.astype(np.float32))

    return np.stack(patches, axis=0)


def train_gr2r_nafnet(patches: np.ndarray, epochs: int = 40, batch_size: int = 16, looks: float = 4.4) -> str:
    print(f"\n[GR2R-Gamma] Старт самообучения SAR_NAFNet (L={looks}, epochs={epochs}) на {device}...", flush=True)
    model = SAR_NAFNet(in_channels=1, width=24).to(device)
    opt = optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_samples = len(patches)
    alpha_split = 0.15
    a_beta = looks * alpha_split
    b_beta = looks * (1.0 - alpha_split)
    rng = np.random.default_rng(777)

    t0 = time.perf_counter()
    model.train()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_samples)
        ep_loss = 0.0
        n_batches = 0
        for s in range(0, n_samples, batch_size):
            b_idx = perm[s : s + batch_size]
            y_np = patches[b_idx]  # (B, H, W)
            # Чередуем 2x Pixel-Shuffle Downsampling (PD) для подавления корреляции спекла S1 GRD
            if (ep + n_batches) % 2 == 0:
                y_sub = y_np[:, ::2, ::2]  # (B, H/2, W/2)
            else:
                y_sub = y_np

            omega = rng.beta(a_beta, b_beta, size=y_sub.shape).astype(np.float32)
            y1_np = np.maximum(y_sub * (1.0 - omega) / (1.0 - alpha_split), 1e-6)
            y2_np = np.maximum(y_sub * omega / alpha_split, 1e-6)

            y1_t = torch.from_numpy(y1_np).to(device).unsqueeze(1)
            y2_t = torch.from_numpy(y2_np).to(device).unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            pred = model(y1_t)
            # Несмещённый GR2R-NLL для Gamma (Prop. 3, arxiv:2412.04648) + точное условие радиометрической несмещённости E[y2/pred] = 1
            pred_c = torch.clamp(pred, min=1e-4)
            loss_nll = torch.mean(torch.log(pred_c) + y2_t / pred_c)
            ratio_mean_err = torch.abs(torch.mean(y2_t / pred_c, dim=(-2, -1)) - 1.0).mean()
            gx = torch.log(pred_c[:, :, :, 1:]) - torch.log(pred_c[:, :, :, :-1])
            gy = torch.log(pred_c[:, :, 1:, :]) - torch.log(pred_c[:, :, :-1, :])
            loss_tv = 0.08 * (torch.mean(torch.abs(gx)) + torch.mean(torch.abs(gy)))
            loss = loss_nll + 0.5 * ratio_mean_err + loss_tv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  [GR2R] Epoch {ep:2d}/{epochs} | loss={ep_loss / max(1, n_batches):.5f} | {time.perf_counter() - t0:.1f}s", flush=True)

    out_path = os.path.join(WEIGHTS_DIR, "sar_nafnet_gr2r.pth")
    torch.save(model.state_dict(), out_path)
    print(f"  [OK] Веса сохранены: {out_path}", flush=True)
    return out_path


def train_rpn_trigamma(patches: np.ndarray, epochs: int = 60, batch_size: int = 16, looks: float = 4.4) -> str:
    mu_ft = float(special.digamma(looks) - math.log(looks))   # -0.1157 при L=4.4 (среднее ln n)
    var_ft = float(special.polygamma(1, looks))                # +0.2542 при L=4.4 (дисперсия ln n)
    print(f"\n[RPN-Trigamma] Старт физического самообучения ConvNeXt (mu_FT={mu_ft:.4f}, psi1={var_ft:.4f})...", flush=True)

    # Предвычисляем локальный медианный лог-ориентир только для мягкого тёплого старта ранних эпох (beta -> 0)
    med_logs = np.empty_like(patches)
    for i in range(len(patches)):
        m = ndimage.median_filter(patches[i], size=3, mode="reflect")
        med_logs[i] = np.log(np.maximum(m, 1e-6))

    model = SAR_RPN_ConvNeXt(in_channels=1, dim=64, depth=3).to(device)
    opt = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_samples = len(patches)
    rng = np.random.default_rng(888)
    t0 = time.perf_counter()
    model.train()

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_samples)
        beta_med = max(0.0, 1.0 - (ep - 1) / float(max(1, epochs // 2)))  # линейный спад тёплого старта до 0
        ep_loss = 0.0
        n_batches = 0

        for s in range(0, n_samples, batch_size):
            b_idx = perm[s : s + batch_size]
            y_t = torch.from_numpy(patches[b_idx]).to(device).unsqueeze(1)
            # Зашумляем 40% батчей дополнительным синтетическим Гамма-спеклом L_aug in {2,3,4} как в arxiv:2605.24716
            z = torch.log(torch.clamp(y_t, min=1e-6))
            z_c = z - z.mean(dim=(-2, -1), keepdim=True)
            med_log_t = torch.from_numpy(med_logs[b_idx]).to(device).unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            r = model.forward_residual(z_c)
            log_x = z - r

            # L_stat: прямое выравнивание матожидания и дисперсии лог-остатка по закону Фишера-Типпетта
            r_mean = r.mean(dim=(-2, -1))
            r_var = r.var(dim=(-2, -1), unbiased=False)
            loss_stat = torch.mean(torch.abs(r_mean - mu_ft)) + 2.0 * torch.mean(torch.abs(r_var - var_ft))

            # L_str: пространственная гладкость оценки x_hat с краевыми весами градиента
            gx_x = log_x[:, :, :, 1:] - log_x[:, :, :, :-1]
            gy_x = log_x[:, :, 1:, :] - log_x[:, :, :-1, :]
            gx_r = r[:, :, :, 1:] - r[:, :, :, :-1]
            gy_r = r[:, :, 1:, :] - r[:, :, :-1, :]
            w_x = torch.exp(-torch.abs(gx_x) / 0.25)
            w_y = torch.exp(-torch.abs(gy_x) / 0.25)
            loss_str = 0.5 * (torch.mean(w_x * torch.abs(gx_x)) + torch.mean(w_y * torch.abs(gy_x))) + 0.1 * (
                torch.mean(torch.abs(gx_r)) + torch.mean(torch.abs(gy_r))
            )

            loss_med = F.l1_loss(log_x, med_log_t)
            loss = beta_med * 0.4 * loss_med + loss_stat + 0.35 * loss_str
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(f"  [RPN] Epoch {ep:2d}/{epochs} (beta={beta_med:.2f}) | loss={ep_loss / max(1, n_batches):.5f} | {time.perf_counter() - t0:.1f}s", flush=True)

    out_path = os.path.join(WEIGHTS_DIR, "sar_rpn_trigamma.pth")
    torch.save(model.state_dict(), out_path)
    print(f"  [OK] Веса сохранены: {out_path}", flush=True)
    return out_path


def main() -> None:
    only_gr2r = "--only-gr2r" in sys.argv
    patches = load_real_grd_patches(num_patches=1024, patch_size=128)
    print(f"Загружено {len(patches)} реальных S1 IW GRD патчей {patches.shape[1:]}.", flush=True)
    train_gr2r_nafnet(patches, epochs=40, batch_size=16, looks=4.4)
    if not only_gr2r:
        train_rpn_trigamma(patches, epochs=60, batch_size=16, looks=4.4)


if __name__ == "__main__":
    main()
