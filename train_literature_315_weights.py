# -*- coding: utf-8 -*-
"""Самообучение весов двух нейросетевых моделей (GR2R-Gamma и RPN-Trigamma), отобранных
из корпуса 315 статей, без чистых эталонов (Ground Truth) и БЕЗ утечки тестовых сцен по умолчанию.

Какие критические баги старой версии устранены (2026-12-09):
1. Утечка данных train = test: добавлен выбор --data-mode {synthetic_correlated, fold_a, fold_b, all_scenes}
   (по умолчанию `synthetic_correlated` на коррелированном спекле Sentinel-1 ENL=4.4, rho(1)=0.386,
   ни один пиксель из 8 тестовых полигонов не попадает в обучение), плюс фильтр nodata <= 1e-5.
2. Срыв GR2R-Gamma в BIAS_FAIL (+0.795 дБ) и ConstErr=1.946:
   - Старое alpha_split = 0.15 при L=4.4 давало Beta(0.66, 3.74) с бесконечным полюсом в нуле
     для y2 = y*omega/alpha. Заменено на alpha_split = 0.25 -> Beta(1.10, 3.30) (плотность ограничена),
     добавлен несмещённый член GR2R-MSE + явная фиксация среднего E[pred] = E[y1].
3. RPN-Trigamma (ConstErr=0.9250 и неработающий комментарий про 40% аугментацию):
   - Теперь реально применяется 40% мультипликативная гамма-аугментация с пересчётом точных
     моментов Фишера-Типпетта (digamma(L_eff) - ln(L_eff), psi_1(L_eff)) по формуле эффективного
     числа взглядов (1/L_eff = 1/L_0 + 1/L_aug), добавлено сохранение линейного среднего.

Запуск:
    python train_literature_315_weights.py [--data-mode synthetic_correlated|fold_a|fold_b|all_scenes] [--only-gr2r]
"""

from __future__ import annotations

import argparse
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
from train_all_model_weights import (
    ALL_SCENES,
    FOLD_A_TRAIN,
    FOLD_B_TRAIN,
    generate_correlated_s1_speckle,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_training_patches(
    num_patches: int = 1024,
    patch_size: int = 128,
    data_mode: str = "synthetic_correlated",
    seed: int = 2026,
) -> np.ndarray:
    """Формирует патчи без чистых эталонов (или на коррелированном S1-спекле, или по fold_a/fold_b)."""
    rng = np.random.default_rng(seed)
    patches = []

    if data_mode in ("fold_a", "fold_b", "all_scenes"):
        if data_mode == "all_scenes":
            print("[ПРЕДУПРЕЖДЕНИЕ] data_mode='all_scenes' обучает на тестовых сценах (in-sample!).", flush=True)
            scenes = ALL_SCENES
        else:
            scenes = FOLD_A_TRAIN if data_mode == "fold_a" else FOLD_B_TRAIN
        raw_maps = []
        for sc in scenes:
            p = os.path.join(DATA_DIR, f"raw_{sc}.npz")
            if os.path.exists(p):
                d = np.load(p)
                for pol in ("vv", "vh"):
                    if pol in d:
                        raw_maps.append(np.maximum(d[pol].astype(np.float32), 1e-6))
        if not raw_maps:
            raise RuntimeError(f"Не найдены raw_*.npz сцены для {data_mode} в {DATA_DIR}")

        tries = 0
        while len(patches) < num_patches and tries < num_patches * 30:
            tries += 1
            src = raw_maps[tries % len(raw_maps)]
            h, w = src.shape
            y0 = int(rng.integers(0, max(1, h - patch_size + 1)))
            x0 = int(rng.integers(0, max(1, w - patch_size + 1)))
            crop = src[y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
            # Строго отбрасываем nodata-блоки (<= 1e-5)
            if float(np.mean(crop <= 1e-5)) > 0.005:
                continue
            crop /= max(float(np.mean(crop)), 1e-6)
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                crop = np.rot90(crop, k_rot)
            if rng.random() < 0.5:
                crop = np.fliplr(crop)
            patches.append(crop.astype(np.float32))
    else:
        # Чисто синтетический не-утекающий режим с коррелированным спеклом Sentinel-1 (ENL=4.4, rho1=0.386)
        P = patch_size
        y_g, x_g = np.mgrid[0:P, 0:P]
        for idx in range(num_patches):
            t = idx % 5
            clean = np.zeros((P, P), dtype=np.float32)
            if t == 0:
                clean[:] = 0.08 + 0.35 * rng.random()
            elif t == 1:
                sr, sc = int(rng.integers(18, 46)), int(rng.integers(18, 46))
                for r0 in range(0, P, sr):
                    for c0 in range(0, P, sc):
                        clean[r0 : r0 + sr, c0 : c0 + sc] = 0.06 + 0.55 * rng.random()
            elif t == 2:
                freq = float(rng.uniform(2.0, 10.0))
                theta = float(rng.uniform(0.0, math.pi))
                rc = (x_g * math.cos(theta) + y_g * math.sin(theta)) / P
                tex = ndimage.gaussian_filter(rng.standard_normal((P, P)).astype(np.float32) * 0.05, sigma=1.8)
                clean[:] = np.clip(0.15 + 0.30 * (0.5 + 0.5 * np.sin(rc * freq * math.pi)) + tex, 0.03, 0.90)
            elif t == 3:
                clean[:] = 0.10
                for r0 in range(6, P - 12, 24):
                    for c0 in range(6, P - 12, 24):
                        clean[r0 : r0 + 10, c0 : c0 + 10] = 0.30 + 0.35 * rng.random()
                        if rng.random() > 0.4:
                            clean[r0 + 2, c0 + 2] = float(rng.uniform(2.0, 15.0))
            else:
                angle = float(rng.random()) * math.pi
                grad = (x_g * math.cos(angle) + y_g * math.sin(angle)) / P
                clean[:] = np.clip(0.05 + 0.55 * grad, 0.03, 0.90)

            noisy = clean * generate_correlated_s1_speckle((P, P), looks=4.4, rng=rng)
            noisy /= max(float(np.mean(noisy)), 1e-6)
            patches.append(noisy.astype(np.float32))

    return np.stack(patches, axis=0)


def train_gr2r_nafnet(patches: np.ndarray, epochs: int = 40, batch_size: int = 16, looks: float = 4.4) -> str:
    print(f"\n[GR2R-Gamma] Старт самообучения SAR_NAFNet (L={looks}, alpha_split=0.25, epochs={epochs}) на {device}...", flush=True)
    model = SAR_NAFNet(in_channels=1, width=24).to(device)
    opt = optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_samples = len(patches)
    # Используем alpha_split=0.25 -> Beta(1.10, 3.30): плотность ограничена в 0 (без полюса 0.66-1),
    # что исключает выбросы нулевых/бесконечных отношений и радиометрический сдвиг.
    alpha_split = 0.25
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
            # 2x Pixel-Shuffle Downsampling (PD) для подавления корреляции спекла S1 GRD
            if (ep + n_batches) % 2 == 0:
                y_sub = y_np[:, ::2, ::2]
            else:
                y_sub = y_np

            omega = rng.beta(a_beta, b_beta, size=y_sub.shape).astype(np.float32)
            y1_np = np.maximum(y_sub * (1.0 - omega) / (1.0 - alpha_split), 1e-5)
            y2_np = np.maximum(y_sub * omega / alpha_split, 1e-5)

            y1_t = torch.from_numpy(y1_np).to(device).unsqueeze(1)
            y2_t = torch.from_numpy(y2_np).to(device).unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            pred = model(y1_t)
            pred_c = torch.clamp(pred, min=1e-4)
            # Совмещаем GR2R-NLL + GR2R-MSE (в статье GR2R-MSE на 0.56 dB лучше NLL на SAR) + точный баланс среднего
            loss_nll = torch.mean(torch.log(pred_c) + torch.clamp(y2_t / pred_c, max=50.0))
            loss_mse = torch.mean((pred_c - y2_t) ** 2)
            mean_bias = torch.abs(pred_c.mean(dim=(-2, -1)) - y1_t.mean(dim=(-2, -1))).mean()
            gx = torch.log(pred_c[:, :, :, 1:]) - torch.log(pred_c[:, :, :, :-1])
            gy = torch.log(pred_c[:, :, 1:, :]) - torch.log(pred_c[:, :, :-1, :])
            loss_tv = 0.05 * (torch.mean(torch.abs(gx)) + torch.mean(torch.abs(gy)))
            loss = 0.5 * loss_nll + 0.5 * loss_mse + 1.0 * mean_bias + loss_tv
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
    mu_ft_base = float(special.digamma(looks) - math.log(looks))
    var_ft_base = float(special.polygamma(1, looks))
    print(f"\n[RPN-Trigamma] Старт физического самообучения ConvNeXt (mu_FT={mu_ft_base:.4f}, psi1={var_ft_base:.4f})...", flush=True)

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
        beta_med = max(0.0, 1.0 - (ep - 1) / float(max(1, epochs // 2)))
        ep_loss = 0.0
        n_batches = 0

        for s in range(0, n_samples, batch_size):
            b_idx = perm[s : s + batch_size]
            y_np = patches[b_idx].copy()
            bs_cur = len(y_np)

            # Реально реализуем 40% мультипликативную гамма-аугментацию (ранее существовал только комментарий).
            # При перемножении исходного спекла L0 и дополнительного Гамма-спекла L_aug результирующее
            # число взглядов равно L_eff = 1 / (1/L0 + 1/L_aug).
            mu_targets = np.full((bs_cur, 1), mu_ft_base, dtype=np.float32)
            var_targets = np.full((bs_cur, 1), var_ft_base, dtype=np.float32)
            for j in range(bs_cur):
                if rng.random() < 0.40:
                    l_aug = float(rng.choice((2.0, 3.0, 4.4)))
                    noise_aug = rng.gamma(shape=l_aug, scale=1.0 / l_aug, size=y_np[j].shape).astype(np.float32)
                    y_np[j] = np.maximum(y_np[j] * noise_aug, 1e-6)
                    l_eff = 1.0 / (1.0 / looks + 1.0 / l_aug)
                    mu_targets[j, 0] = float(special.digamma(l_eff) - math.log(l_eff))
                    var_targets[j, 0] = float(special.polygamma(1, l_eff))

            y_t = torch.from_numpy(y_np).to(device).unsqueeze(1)
            mu_t = torch.from_numpy(mu_targets).to(device)
            var_t = torch.from_numpy(var_targets).to(device)

            z = torch.log(torch.clamp(y_t, min=1e-6))
            z_c = z - z.mean(dim=(-2, -1), keepdim=True)
            med_log_t = torch.from_numpy(med_logs[b_idx]).to(device).unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            r = model.forward_residual(z_c)
            log_x = z - r
            x_hat_lin = torch.exp(torch.clamp(log_x, min=-14.0, max=8.0))

            r_mean = r.mean(dim=(-2, -1))
            r_var = r.var(dim=(-2, -1), unbiased=False)
            loss_stat = torch.mean(torch.abs(r_mean - mu_t)) + 2.0 * torch.mean(torch.abs(r_var - var_t))

            gx_x = log_x[:, :, :, 1:] - log_x[:, :, :, :-1]
            gy_x = log_x[:, :, 1:, :] - log_x[:, :, :-1, :]
            gx_r = r[:, :, :, 1:] - r[:, :, :, :-1]
            gy_r = r[:, :, 1:, :] - r[:, :, :-1, :]
            w_x = torch.exp(-torch.abs(gx_x) / 0.25)
            w_y = torch.exp(-torch.abs(gy_x) / 0.25)
            loss_str = 0.5 * (torch.mean(w_x * torch.abs(gx_x)) + torch.mean(w_y * torch.abs(gy_x))) + 0.1 * (
                torch.mean(torch.abs(gx_r)) + torch.mean(torch.abs(gy_r))
            )

            # Явное сохранение радиометрического среднего и подавление остатка на постоянных патчах
            bias_pen = torch.abs(x_hat_lin.mean(dim=(-2, -1)) - y_t.mean(dim=(-2, -1))).mean()
            zero_res = model.forward_residual(torch.zeros((1, 1, 32, 32), device=device))
            loss_const = torch.mean(torch.abs(zero_res))

            loss_med = F.l1_loss(log_x, med_log_t)
            loss = beta_med * 0.4 * loss_med + loss_stat + 0.35 * loss_str + 0.8 * bias_pen + 0.25 * loss_const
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
    parser = argparse.ArgumentParser(description="Самообучение GR2R-Gamma и RPN-Trigamma без GT и без утечки сцен")
    parser.add_argument("--only-gr2r", action="store_true")
    parser.add_argument(
        "--data-mode",
        choices=("synthetic_correlated", "fold_a", "fold_b", "all_scenes"),
        default="synthetic_correlated",
    )
    parser.add_argument("--num-patches", type=int, default=1024)
    args = parser.parse_args()

    patches = load_training_patches(num_patches=args.num_patches, patch_size=128, data_mode=args.data_mode)
    print(f"Загружено {len(patches)} патчей ({args.data_mode}) размера {patches.shape[1:]}.", flush=True)
    train_gr2r_nafnet(patches, epochs=40, batch_size=16, looks=4.4)
    if not args.only_gr2r:
        train_rpn_trigamma(patches, epochs=60, batch_size=16, looks=4.4)


if __name__ == "__main__":
    main()
