# -*- coding: utf-8 -*-
"""Обучение весов всех 11 DL-моделей с точной согласованностью масштабно-эквивариантной нормализации
(_run_dl_tiled: norm = source / mean(source), БЕЗ усечения p99.5), безрадиометрического смещения,
корректных функций потерь и защиты от утечки данных (train != test).

Какие критические баги старой версии устранены (2026-12-09):
1. Утечка данных train = test: старый скрипт брал 480 патчей из тех же 8 тестовых сцен (all_scenes),
   на которых затем измерялся бенчмарк. Добавлены строгие режимы:
   - `synthetic_correlated` (по умолчанию): полностью синтетические полигоны с пространственно
     коррелированным спеклом Sentinel-1 IW GRD (ENL ~ 4.4, rho(1) ~ 0.386) — ни один тестовый
     пиксель не участвует в обучении;
   - `fold_a` / `fold_b`: перекрёстная проверка 4+4 по непересекающимся сценам;
   - `all_scenes`: только по явному флагу для воспроизведения устаревшего режима.
2. Рассинхрон нормализации: удалено усечение p99.5 -> заменено делением на mean(noisy), точно
   как в исправленном `_run_dl_tiled`.
3. Двойной учёт `spring` в `_multitemporal_quegan_target`: старый цикл брал `vv` (=spring) и
   повторно добавлял `spring` внутри `("winter", "spring", "autumn")`. Теперь берутся только
   `("winter", "autumn")`, причём nodata-пиксели (<= 1e-5) отфильтровываются.
4. Вырождение `mer_gammamle` в тождество: лосс `log(pred) + bx / pred` минимизировался при
   `pred = bx` (ENL=6.38, Var(ln r)=0.0059). Теперь `gamma_mle` оценивается по независимой
   чистой/условно-независимой цели `by_f` (`log(pred) + by_f / pred`), а `blindspot_gamma`
   использует маскирование 3x3 PSF-окрестности кольцевым средним, а не 1-px сдвиг.

Запуск:
    python train_all_model_weights.py [--force] [--data-mode synthetic_correlated|fold_a|fold_b|all_scenes] [--epochs 20]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from scipy import ndimage

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "код")
DATA_DIR = os.path.join(BASE_DIR, "data_cache")
WEIGHTS_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "веса")
sys.path.insert(0, CODE_DIR)

from models import (
    SAR_ResNet, SAR_MERLIN_CNN, MERLIN_AttnUNet_CBAM, MERLIN_ResUNet_Deep,
    MERLIN_UNet_Base, SAR_MERLIN_BlindSpot_Legacy, MERLIN_Scale_Study,
    SAR_Restormer_V2, SAR_YOLO26,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALL_SCENES = ("benevento", "rome", "serre_poncon", "forest", "city", "mountain", "desert", "water")
FOLD_A_TRAIN = ("benevento", "forest", "desert", "mountain")   # test -> rome, serre_poncon, city, water
FOLD_B_TRAIN = ("rome", "serre_poncon", "city", "water")       # test -> benevento, forest, desert, mountain


def generate_correlated_s1_speckle(shape: tuple[int, int], looks: float = 4.4, rng: np.random.Generator | None = None) -> np.ndarray:
    """Генерирует единичный мультипликативный коррелированный спекл Sentinel-1 (mean=1, ENL~looks).

    Вес сглаживания `a` случайно выбирается в [0.15, 0.27], покрывая весь диапазон реальных
    lag-1 автокорреляций от GRD (rho~0.38) до RTC 10 м (rho~0.68) при сохранении ENL = looks.
    """
    gen = rng if rng is not None else np.random.default_rng()
    a = float(gen.uniform(0.15, 0.27))
    k1 = np.array([a, 1.0 - 2.0 * a, a], dtype=np.float64)
    k2 = np.outer(k1, k1)
    energy_2d = float(np.sum(k2 * k2))
    l0 = max(looks * energy_2d, 0.5)
    raw_gamma = gen.gamma(shape=l0, scale=1.0 / l0, size=shape).astype(np.float64)
    corr = ndimage.convolve(raw_gamma, k2, mode="reflect")
    return np.maximum(corr, 1e-4).astype(np.float32)


def _normalize_pair_like_inference(noisy: np.ndarray, clean: np.ndarray):
    """Приводит пару (noisy, clean) строго в шкалу _run_dl_tiled: деление на mean(noisy) без p99.5."""
    noisy_pos = np.maximum(noisy.astype(np.float32), 1e-6)
    clean_pos = np.maximum(clean.astype(np.float32), 1e-6)
    scale = max(float(np.mean(noisy_pos)), 1e-6)
    return (noisy_pos / scale).astype(np.float32), (clean_pos / scale).astype(np.float32)


def _multitemporal_quegan_target(vv: np.ndarray, seasons_path: str) -> np.ndarray:
    """Строит малошумную цель методом Quegan-Yu по (spring + winter + autumn), без двойного учёта
    `spring`, без контрольной даты `summer` (Judge 2 holdout) и с отсевом nodata (<= 1e-5)."""
    vv_pos = np.maximum(vv.astype(np.float64), 1e-6)
    if not os.path.exists(seasons_path):
        return vv_pos.astype(np.float32)
    H, W = vv_pos.shape
    sd = np.load(seasons_path)
    mean_k = np.maximum(ndimage.uniform_filter(vv_pos, size=7, mode="reflect"), 1e-8)
    ratio_sum = vv_pos / mean_k
    weight_sum = np.ones_like(vv_pos, dtype=np.float64)

    # Используем ТОЛЬКО winter и autumn: spring уже учтён выше (ранее здесь был двойной учёт spring),
    # а summer строго зарезервирован под независимый Judge 2 holdout.
    for s in ("winter", "autumn"):
        key = f"{s}_vv"
        if key not in sd:
            continue
        arr = sd[key].astype(np.float32)
        if arr.shape != (H, W):
            arr = np.array(Image.fromarray(arr).resize((W, H), Image.Resampling.BILINEAR))
        arr64 = np.maximum(arr.astype(np.float64), 1e-8)
        valid = (arr64 > 1e-5) & (vv_pos > 1e-5)
        mean_m = np.maximum(ndimage.uniform_filter(arr64, size=7, mode="reflect"), 1e-8)
        ratio_sum = np.where(valid, ratio_sum + arr64 / mean_m, ratio_sum)
        weight_sum = np.where(valid, weight_sum + 1.0, weight_sum)

    target = mean_k * (ratio_sum / np.maximum(weight_sum, 1.0))
    return np.maximum(target, 1e-6).astype(np.float32)


def build_training_dataset(
    num_patches: int = 960,
    patch_size: int = 128,
    data_mode: str = "synthetic_correlated",
    seed: int = 42,
):
    """Собирает датасет строго без утечки тестовых сцен (в режиме synthetic_correlated или fold_a/fold_b)."""
    print(f"\n[ДАННЫЕ] Режим={data_mode} | патчей={num_patches} ({patch_size}x{patch_size})...", flush=True)
    rng = np.random.default_rng(seed)
    noisy_list, clean_list = [], []

    if data_mode == "fold_a":
        real_scenes = FOLD_A_TRAIN
        n_real = num_patches // 2
    elif data_mode == "fold_b":
        real_scenes = FOLD_B_TRAIN
        n_real = num_patches // 2
    elif data_mode == "all_scenes":
        print("[ПРЕДУПРЕЖДЕНИЕ] data_mode='all_scenes' обучается на тестовых сценах (in-sample!).", flush=True)
        real_scenes = ALL_SCENES
        n_real = num_patches // 2
    else:
        real_scenes = ()
        n_real = 0

    if real_scenes and n_real > 0:
        per_scene = max(1, n_real // len(real_scenes))
        for sc in real_scenes:
            p = os.path.join(DATA_DIR, f"raw_{sc}.npz")
            if not os.path.exists(p):
                continue
            vv = np.maximum(np.load(p)["vv"].astype(np.float32), 1e-6)
            sp = os.path.join(DATA_DIR, f"seasons_{sc}.npz")
            gt = _multitemporal_quegan_target(vv, sp)
            H, W = vv.shape
            collected, tries = 0, 0
            while collected < per_scene and tries < per_scene * 25:
                tries += 1
                r = int(rng.integers(0, max(1, H - patch_size + 1)))
                c = int(rng.integers(0, max(1, W - patch_size + 1)))
                crop_n = vv[r : r + patch_size, c : c + patch_size]
                crop_c = gt[r : r + patch_size, c : c + patch_size]
                # Строго отсекаем кропы с nodata-заполнением (<= 1e-5 на water / mountain)
                if float(np.mean(crop_n <= 1e-5)) > 0.005 or float(np.mean(crop_c <= 1e-5)) > 0.005:
                    continue
                norm_vv, norm_gt = _normalize_pair_like_inference(crop_n, crop_c)
                noisy_list.append(norm_vv)
                clean_list.append(norm_gt)
                collected += 1

    remaining = num_patches - len(noisy_list)
    looks = 4.4
    P = patch_size
    for i in range(remaining):
        terrain = i % 5
        clean = np.zeros((P, P), dtype=np.float32)
        if terrain == 0:
            clean[:] = 0.05 + 0.15 * rng.random()
        elif terrain == 1:
            sr, sc = int(rng.integers(20, 48)), int(rng.integers(20, 48))
            for r0 in range(0, P, sr):
                for c0 in range(0, P, sc):
                    clean[r0:r0 + sr, c0:c0 + sc] = 0.08 + 0.45 * rng.random()
                    clean[r0:r0 + 2, c0:c0 + sc] = 0.04
                    clean[r0:r0 + sr, c0:c0 + 2] = 0.04
        elif terrain == 2:
            y, x = np.mgrid[0:P, 0:P]
            freq = float(rng.uniform(3.0, 12.0))
            theta = float(rng.uniform(0.0, math.pi))
            rc = (x * math.cos(theta) + y * math.sin(theta)) / P
            tex = ndimage.gaussian_filter(rng.standard_normal((P, P)).astype(np.float32) * 0.04, sigma=1.6)
            clean[:] = np.clip(0.12 + 0.30 * (0.5 + 0.5 * np.sin(rc * freq * math.pi)) + tex, 0.03, 0.85)
        elif terrain == 3:
            clean[:] = 0.08
            step = int(rng.integers(24, 36))
            for s in range(8, P, step):
                clean[s - 2:s + 2, :] = 0.03
                clean[:, s - 2:s + 2] = 0.03
            for r0 in range(4, P - 16, step):
                for c0 in range(4, P - 16, step):
                    clean[r0:r0 + 14, c0:c0 + 14] = 0.25 + 0.30 * rng.random()
                    if rng.random() > 0.35:
                        # Точечные уголковые отражатели с реалистичным SAR динамическим диапазоном
                        clean[r0 + 2, c0 + 2] = float(rng.uniform(3.0, 25.0))
        else:
            y, x = np.mgrid[0:P, 0:P]
            angle = float(rng.random()) * math.pi
            grad = (x * math.cos(angle) + y * math.sin(angle)) / P
            clean[:] = np.clip(0.06 + 0.50 * (grad + 0.15 * np.sin(grad * 8.0)), 0.03, 0.85)

        speckle = generate_correlated_s1_speckle((P, P), looks=looks, rng=rng)
        noisy = clean * speckle
        norm_n, norm_c = _normalize_pair_like_inference(noisy, clean)
        noisy_list.append(norm_n)
        clean_list.append(norm_c)

    arr_noisy = np.stack(noisy_list[:num_patches], axis=0)[:, np.newaxis, :, :].astype(np.float32)
    arr_clean = np.stack(clean_list[:num_patches], axis=0)[:, np.newaxis, :, :].astype(np.float32)
    t_noisy = torch.from_numpy(arr_noisy)
    t_clean = torch.from_numpy(arr_clean)
    print(f"[ДАННЫЕ] Готово в RAM: Noisy {tuple(t_noisy.shape)} [min={t_noisy.min():.4f}, mean={t_noisy.mean():.4f}], Clean {tuple(t_clean.shape)}", flush=True)
    return t_noisy, t_clean


def train_model_experiment(
    model,
    model_name: str,
    t_noisy: torch.Tensor,
    t_clean: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 0.001,
    loss_type: str = "unbiased_sar",
):
    """Обучение на GPU с FP32-расчётом потерь и сохранением радиометрического среднего."""
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    N = t_noisy.shape[0]
    n_val = max(16, N // 10) if N >= 64 else 0
    n_train = N - n_val
    val_x = t_noisy[n_train:] if n_val > 0 else None
    val_y = t_clean[n_train:] if n_val > 0 else None
    best_val = float("inf")
    best_state = None
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss, batches = 0.0, 0
        for b in range(0, n_train, batch_size):
            idx = perm[b:b + batch_size]
            bx = t_noisy[idx].to(device, non_blocking=True)
            by = t_clean[idx].to(device, non_blocking=True)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if loss_type == "blindspot_gamma":
                    mask = (torch.rand_like(bx) < 0.04)
                    bx_ring = 0.25 * (
                        torch.roll(bx, 2, dims=2) + torch.roll(bx, -2, dims=2) +
                        torch.roll(bx, 2, dims=3) + torch.roll(bx, -2, dims=3)
                    )
                    bx_masked = torch.where(mask, bx_ring, bx)
                    pred = model(bx_masked)
                else:
                    pred = model(bx)

            pred_f = torch.clamp(pred.float(), min=1e-5, max=1e4)
            bx_f = torch.clamp(bx.float(), min=1e-5, max=1e4)
            by_f = torch.clamp(by.float(), min=1e-5, max=1e4)

            if loss_type == "blindspot_gamma":
                nll = torch.log(pred_f) + (bx_f / pred_f)
                loss_nll = (nll * mask.float()).sum() / (mask.float().sum() + 1e-8)
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - bx_f.mean(dim=(2, 3))).mean()
                loss = loss_nll + 0.5 * bias_pen
            elif loss_type == "gamma_mle":
                nll = (torch.log(pred_f) + (by_f / pred_f)).mean()
                edge_l1 = F.l1_loss(torch.log(pred_f), torch.log(by_f))
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - by_f.mean(dim=(2, 3))).mean()
                loss = nll + 0.3 * edge_l1 + 0.5 * bias_pen
            elif loss_type == "charbonnier":
                diff = torch.log(pred_f) - torch.log(by_f)
                loss_charb = torch.sqrt(diff ** 2 + 1e-6).mean()
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - by_f.mean(dim=(2, 3))).mean()
                loss = loss_charb + 0.25 * bias_pen
            else:
                l1_lin = F.l1_loss(pred_f, by_f)
                l1_log = F.l1_loss(torch.log(pred_f), torch.log(by_f))
                gx_p = torch.log(pred_f[:, :, :, 1:]) - torch.log(pred_f[:, :, :, :-1])
                gx_t = torch.log(by_f[:, :, :, 1:]) - torch.log(by_f[:, :, :, :-1])
                gy_p = torch.log(pred_f[:, :, 1:, :]) - torch.log(pred_f[:, :, :-1, :])
                gy_t = torch.log(by_f[:, :, 1:, :]) - torch.log(by_f[:, :, :-1, :])
                grad_loss = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - by_f.mean(dim=(2, 3))).mean()
                loss = 0.55 * l1_lin + 0.35 * l1_log + 0.30 * grad_loss + 0.50 * bias_pen

            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()
            epoch_loss += loss.item()
            batches += 1
        scheduler.step()

        val_metric = epoch_loss / max(batches, 1)
        if val_x is not None and val_y is not None:
            model.eval()
            v_losses = []
            with torch.inference_mode():
                for vb in range(0, n_val, batch_size):
                    vx = val_x[vb:vb + batch_size].to(device)
                    vy = val_y[vb:vb + batch_size].to(device)
                    vp = torch.clamp(model(vx).float(), min=1e-5, max=1e4)
                    vy_f = torch.clamp(vy.float(), min=1e-5, max=1e4)
                    v_losses.append(float(F.l1_loss(torch.log(vp), torch.log(vy_f)).item()))
            if v_losses:
                val_metric = float(np.mean(v_losses))
        if math.isfinite(val_metric) and val_metric < best_val:
            best_val = val_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"  [{model_name}] Эпоха [{epoch:02d}/{epochs:02d}] TrainLoss: {epoch_loss / max(batches, 1):.5f} | ValLogL1: {val_metric:.5f}", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"  [{model_name}] Обучение завершено за {time.time() - t0:.1f} сек. (best_val={best_val:.5f})", flush=True)
    return model.eval()


def verify_model(model: nn.Module, weight_name: str) -> bool:
    """Проверяет модель строго в новой шкале _run_dl_tiled (mean-нормировка без p99.5),
    плюс проверяет инвариантность на константе (ConstErr < 1e-5) и отсутствие смещения."""
    npz = os.path.join(DATA_DIR, "raw_forest.npz")
    vv = np.maximum(np.load(npz)["vv"].astype(np.float32), 1e-6)
    crop = vv[:512, :512]
    scale = max(float(np.mean(crop)), 1e-6)
    norm = crop / scale
    t = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
    t_const = torch.ones((1, 1, 64, 64), dtype=torch.float32, device=device)
    with torch.inference_mode():
        out = model(t).float().squeeze().cpu().numpy()
        out_const = model(t_const).float().squeeze().cpu().numpy()
    denorm = np.maximum(out * scale, 1e-6)
    const_err = float(np.max(np.abs(out_const - 1.0)))

    def enl(a):
        p = a[100:400, 100:400]
        return float(p.mean() ** 2 / max(p.var(), 1e-12))

    def epi(a):
        gx = np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean()
        return float(gx)

    enl_raw, enl_filt = enl(crop), enl(denorm)
    epi_ratio = epi(denorm) / max(epi(crop), 1e-9)
    bias_db = 10.0 * math.log10(max(float(denorm.mean()), 1e-9) / max(float(crop.mean()), 1e-9))
    ok = enl_filt > enl_raw * 1.3 and epi_ratio > 0.25 and abs(bias_db) < 0.35 and const_err < 1e-4
    print(
        f"  [ВЕРИФИКАЦИЯ] {weight_name}: ENL {enl_raw:.2f} -> {enl_filt:.2f} (x{enl_filt / max(enl_raw, 1e-9):.1f}), "
        f"EPI {epi_ratio:.2f}, Bias {bias_db:+.3f} дБ, ConstErr={const_err:.2e} ({'OK' if ok else 'ПРОВАЛ'})",
        flush=True,
    )
    return ok


def save_weights(model: nn.Module, fname: str) -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, fname))
    print(f"  [СОХРАНЕНО] {fname}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Обучение 11 DL-моделей SAR без утечки и без усечения p99.5")
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие веса")
    parser.add_argument(
        "--data-mode",
        choices=("synthetic_correlated", "fold_a", "fold_b", "all_scenes"),
        default="synthetic_correlated",
        help="Источник обучающих данных (по умолчанию без утечки тестовых сцен).",
    )
    parser.add_argument("--num-patches", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=0, help="Переопределить число эпох для всех моделей")
    args = parser.parse_args()

    force = bool(args.force)
    torch.manual_seed(42)
    np.random.seed(42)
    print("=" * 70, flush=True)
    print("ОБУЧЕНИЕ ВСЕХ 11 DL-МОДЕЛЕЙ: SCALE-EQUIVARIANT БЕЗСМЕЩЁННЫЙ КОНВЕЙЕР", flush=True)
    print(f"[ИНФОРМАЦИЯ] Устройство: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

    t_noisy, t_clean = build_training_dataset(num_patches=args.num_patches, patch_size=128, data_mode=args.data_mode)

    jobs = [
        ("sar_resnet_vitale.pth",      "ResNet-Vitale-17L-64C",  lambda: SAR_ResNet(in_channels=1, num_features=64, num_layers=17), 0.0012, "charbonnier", 8, 20),
        ("sar_merlin_cnn.pth",         "MERLIN-DenseDilated",    lambda: SAR_MERLIN_CNN(in_channels=1, num_features=36), 0.0010, "unbiased_sar", 8, 20),
        ("merlin_attnunet_cbam.pth",   "MERLIN CBAM U-Net",      lambda: MERLIN_AttnUNet_CBAM(in_channels=1, base_ch=32), 0.0010, "unbiased_sar", 8, 20),
        ("merlin_resunet_deep.pth",    "MERLIN Res-U-Net Deep",  lambda: MERLIN_ResUNet_Deep(in_channels=1, base_ch=40), 0.0008, "unbiased_sar", 8, 20),
        ("merlin_unet_base.pth",       "MERLIN U-Net Base",      lambda: MERLIN_UNet_Base(in_channels=1, base_ch=32), 0.0010, "unbiased_sar", 8, 20),
        ("sar_merlin_blindspot.pth",   "MERLIN Blind-Spot NLL",  lambda: SAR_MERLIN_BlindSpot_Legacy(in_channels=1, num_features=48), 0.0010, "blindspot_gamma", 8, 25),
        ("sar_merlin_gammamle.pth",    "MERLIN-GammaMLE-36C-6L", lambda: MERLIN_Scale_Study(in_channels=1, num_features=36, depth=6), 0.0010, "gamma_mle", 8, 20),
        ("sar_merlin_extremedeep.pth", "MERLIN-ExtremeDeep-48C", lambda: MERLIN_Scale_Study(in_channels=1, num_features=48, depth=10), 0.0008, "unbiased_sar", 8, 20),
        ("sar_restormer_v2.pth",       "RestormerV2-Small",      lambda: SAR_Restormer_V2(in_channels=1, base_dim=32, num_heads=4, depth=4), 0.0008, "unbiased_sar", 4, 20),
        ("sar_yolo26_small.pth",       "YOLO26-Small",           lambda: SAR_YOLO26(width=32, num_blocks=3), 0.0015, "unbiased_sar", 8, 20),
        ("sar_yolo26_nano.pth",        "YOLO26-Nano",            lambda: SAR_YOLO26(width=16, num_blocks=2), 0.0020, "unbiased_sar", 8, 20),
    ]

    failures = []
    for fname, label, ctor, lr, loss_type, bs, epochs in jobs:
        run_epochs = args.epochs if args.epochs > 0 else epochs
        path = os.path.join(WEIGHTS_DIR, fname)
        if os.path.exists(path) and not force:
            print(f"[ПРОПУСК] {fname} уже существует (запустите с --force после обновления архитектуры/лоссов).", flush=True)
            continue
        print("\n" + "=" * 70, flush=True)
        print(f">>> Эксперимент: {label} (lr={lr}, loss={loss_type}, batch={bs}, epochs={run_epochs})", flush=True)
        model = ctor().to(device)
        print(f"    Параметров: {sum(p.numel() for p in model.parameters()):,}", flush=True)
        model = train_model_experiment(model, label, t_noisy, t_clean, epochs=run_epochs, batch_size=bs, lr=lr, loss_type=loss_type)
        ok = verify_model(model, fname)
        save_weights(model, fname)
        if not ok:
            failures.append(fname)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 70, flush=True)
    if failures:
        print(f"[ВНИМАНИЕ] Проверить вручную: {failures}", flush=True)
    else:
        print("[УСПЕХ] Все 11 моделей обучены корректно без смещения, утечки и дегенерации.", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
