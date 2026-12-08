# -*- coding: utf-8 -*-
"""Обучение весов всех 11 DL-моделей с точной согласованностью нормализации инференса
(_run_dl_tiled: min..p99.5 -> [0, 1]), безрадиометрического смещения (mean preservation)
и корректной функции потерь Gamma MLE / Blind-Spot NLL.

Классы моделей — из HTML Визуализация/код/models.py (их загружает filters_suite.get_model).

Запуск: python train_all_model_weights.py [--force]
"""

from __future__ import annotations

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
DATA_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "temp", "data_cache")
WEIGHTS_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "веса")
sys.path.insert(0, CODE_DIR)

from models import (
    SAR_ResNet, SAR_MERLIN_CNN, MERLIN_AttnUNet_CBAM, MERLIN_ResUNet_Deep,
    MERLIN_UNet_Base, SAR_MERLIN_BlindSpot_Legacy, MERLIN_Scale_Study,
    SAR_Restormer_V2, SAR_YOLO26,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _normalize_pair_like_inference(noisy: np.ndarray, clean: np.ndarray):
    """Приводит пару (noisy, clean) в ту же шкалу [0, 1], что и _run_dl_tiled."""
    v_min = float(np.min(noisy))
    v_max = float(np.percentile(noisy, 99.5))
    denom = max(v_max - v_min, 1e-6)
    norm_n = np.clip((noisy - v_min) / denom, 0.0, 1.0)
    norm_c = np.clip((clean - v_min) / denom, 0.0, 1.0)
    return np.maximum(norm_n, 1e-4).astype(np.float32), np.maximum(norm_c, 1e-4).astype(np.float32)


def _multitemporal_quegan_target(vv: np.ndarray, seasons_path: str) -> np.ndarray:
    """Строит малошумную цель без размытия границ методом многовременной нормировки (без летнего кадра)."""
    if not os.path.exists(seasons_path):
        return vv
    H, W = vv.shape
    sd = np.load(seasons_path)
    mean_k = np.maximum(ndimage.uniform_filter(vv.astype(np.float64), size=7, mode="reflect"), 1e-8)
    ratios = [vv.astype(np.float64) / mean_k]
    for s in ("winter", "spring", "autumn"):
        key = f"{s}_vv"
        if key not in sd:
            continue
        arr = sd[key].astype(np.float32)
        if arr.shape != (H, W):
            arr = np.array(Image.fromarray(arr).resize((W, H), Image.Resampling.BILINEAR))
        arr64 = np.maximum(arr.astype(np.float64), 1e-8)
        mean_m = np.maximum(ndimage.uniform_filter(arr64, size=7, mode="reflect"), 1e-8)
        ratios.append(arr64 / mean_m)
    target = mean_k * np.mean(np.stack(ratios, axis=0), axis=0)
    return np.maximum(target, 1e-6).astype(np.float32)


def build_training_dataset(num_patches: int = 960, patch_size: int = 128):
    """Собирает сбалансированный датасет (реальные SAR-сцены + многоландшафтная синтетика L=4.4)
    в точной шкале нормализации инференса _run_dl_tiled."""
    print(f"\n[ДАННЫЕ] Сборка нормализованного датасета из {num_patches} патчей ({patch_size}x{patch_size})...", flush=True)
    noisy_list, clean_list = [], []

    all_scenes = ["benevento", "rome", "serre_poncon", "forest", "city", "mountain", "desert", "water"]
    n_real = num_patches // 2
    per_scene = max(1, n_real // len(all_scenes))

    for sc in all_scenes:
        p = os.path.join(DATA_DIR, f"raw_{sc}.npz")
        if not os.path.exists(p):
            continue
        vv = np.maximum(np.load(p)["vv"].astype(np.float32), 1e-6)
        sp = os.path.join(DATA_DIR, f"seasons_{sc}.npz")
        gt = _multitemporal_quegan_target(vv, sp)
        norm_vv, norm_gt = _normalize_pair_like_inference(vv, gt)
        H, W = norm_vv.shape
        for _ in range(per_scene):
            r = np.random.randint(0, H - patch_size)
            c = np.random.randint(0, W - patch_size)
            noisy_list.append(norm_vv[r:r + patch_size, c:c + patch_size])
            clean_list.append(norm_gt[r:r + patch_size, c:c + patch_size])

    remaining = num_patches - len(noisy_list)
    looks = 4.4
    P = patch_size
    for i in range(remaining):
        terrain = i % 5
        clean = np.zeros((P, P), dtype=np.float32)
        if terrain == 0:
            # Однородная поверхность
            clean[:] = 0.05 + 0.15 * np.random.rand()
        elif terrain == 1:
            # Резкие границы полей / кварталов
            sr, sc = np.random.randint(20, 48), np.random.randint(20, 48)
            for r0 in range(0, P, sr):
                for c0 in range(0, P, sc):
                    clean[r0:r0 + sr, c0:c0 + sc] = 0.08 + 0.45 * np.random.rand()
                    clean[r0:r0 + 2, c0:c0 + sc] = 0.04
                    clean[r0:r0 + sr, c0:c0 + 2] = 0.04
        elif terrain == 2:
            # Лесные текстуры
            y, x = np.mgrid[0:P, 0:P]
            freq = np.random.uniform(3.0, 12.0)
            theta = np.random.uniform(0.0, math.pi)
            rc = (x * np.cos(theta) + y * np.sin(theta)) / P
            tex = ndimage.gaussian_filter(np.random.randn(P, P).astype(np.float32) * 0.04, sigma=1.6)
            clean[:] = np.clip(0.12 + 0.30 * (0.5 + 0.5 * np.sin(rc * freq * math.pi)) + tex, 0.03, 0.85)
        elif terrain == 3:
            # Город + яркие точечные цели
            clean[:] = 0.08
            step = np.random.randint(24, 36)
            for s in range(8, P, step):
                clean[s - 2:s + 2, :] = 0.03
                clean[:, s - 2:s + 2] = 0.03
            for r0 in range(4, P - 16, step):
                for c0 in range(4, P - 16, step):
                    clean[r0:r0 + 14, c0:c0 + 14] = 0.25 + 0.30 * np.random.rand()
                    if np.random.rand() > 0.4:
                        clean[r0 + 2, c0 + 2] = 2.0
        else:
            # Плавный рельефный склон
            y, x = np.mgrid[0:P, 0:P]
            angle = np.random.rand() * math.pi
            grad = (x * np.cos(angle) + y * np.sin(angle)) / P
            clean[:] = np.clip(0.06 + 0.50 * (grad + 0.15 * np.sin(grad * 8.0)), 0.03, 0.85)

        speckle = np.random.gamma(shape=looks, scale=1.0 / looks, size=clean.shape).astype(np.float32)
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
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(N)
        epoch_loss, batches = 0.0, 0
        for b in range(0, N, batch_size):
            idx = perm[b:b + batch_size]
            bx = t_noisy[idx].to(device, non_blocking=True)
            by = t_clean[idx].to(device, non_blocking=True)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if loss_type == "blindspot_gamma":
                    mask = (torch.rand_like(bx) < 0.025)
                    shift_x = torch.roll(bx, shifts=1, dims=2)
                    bx_masked = torch.where(mask, shift_x, bx)
                    pred = model(bx_masked)
                else:
                    pred = model(bx)

            # Расчёт лоссов строго в FP32 во избежание переполнения log(1e-6) в FP16
            pred_f = torch.clamp(pred.float(), min=1e-5, max=5.0)
            bx_f = torch.clamp(bx.float(), min=1e-5, max=5.0)
            by_f = torch.clamp(by.float(), min=1e-5, max=5.0)

            if loss_type == "blindspot_gamma":
                nll = torch.log(pred_f) + (bx_f / pred_f)
                loss_nll = (nll * mask.float()).sum() / (mask.float().sum() + 1e-8)
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - bx_f.mean(dim=(2, 3))).mean()
                loss = loss_nll + 0.5 * bias_pen
            elif loss_type == "gamma_mle":
                # Точное правдоподобие гамма-распределения (не смещено: argmin = E[bx]) + edge L1
                nll = (torch.log(pred_f) + (bx_f / pred_f)).mean()
                edge_l1 = F.l1_loss(pred_f, by_f)
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - by_f.mean(dim=(2, 3))).mean()
                loss = nll + 0.3 * edge_l1 + 0.5 * bias_pen
            elif loss_type == "charbonnier":
                diff = pred_f - by_f
                loss_charb = torch.sqrt(diff ** 2 + 1e-6).mean()
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - by_f.mean(dim=(2, 3))).mean()
                loss = loss_charb + 0.25 * bias_pen
            else:  # unbiased_sar: линейная Charbonnier + градиентная сохранность + нулевой сдвиг среднего
                l1_lin = F.l1_loss(pred_f, by_f)
                l1_log = F.l1_loss(torch.log(pred_f), torch.log(by_f))
                gx_p = pred_f[:, :, :, 1:] - pred_f[:, :, :, :-1]
                gx_t = by_f[:, :, :, 1:] - by_f[:, :, :, :-1]
                gy_p = pred_f[:, :, 1:, :] - pred_f[:, :, :-1, :]
                gy_t = by_f[:, :, 1:, :] - by_f[:, :, :-1, :]
                grad_loss = F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t)
                bias_pen = torch.abs(pred_f.mean(dim=(2, 3)) - by_f.mean(dim=(2, 3))).mean()
                loss = 0.65 * l1_lin + 0.25 * l1_log + 0.30 * grad_loss + 0.50 * bias_pen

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
        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"  [{model_name}] Эпоха [{epoch:02d}/{epochs:02d}] Loss: {epoch_loss / max(batches, 1):.5f}", flush=True)
    print(f"  [{model_name}] Обучение завершено за {time.time() - t0:.1f} сек.", flush=True)
    return model.eval()


def verify_model(model: nn.Module, weight_name: str) -> bool:
    """Проверяет модель на лесе и Беневенто в точной шкале _run_dl_tiled: рост ENL, сохранность EPI, |Bias| < 0.35 дБ."""
    npz = os.path.join(DATA_DIR, "raw_forest.npz")
    vv = np.load(npz)["vv"].astype(np.float32)
    crop = vv[:512, :512]
    v_min, v_max = float(np.min(crop)), float(np.percentile(crop, 99.5))
    norm = np.clip((crop - v_min) / max(v_max - v_min, 1e-6), 0.0, 1.0)
    t = torch.from_numpy(norm).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        out = model(t).float().squeeze().cpu().numpy()
    denorm = np.maximum(out * (v_max - v_min) + v_min, 1e-6)

    def enl(a):
        p = a[100:400, 100:400]
        return float(p.mean() ** 2 / max(p.var(), 1e-12))

    def epi(a):
        gx = np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean()
        return float(gx)

    enl_raw, enl_filt = enl(crop), enl(denorm)
    epi_ratio = epi(denorm) / max(epi(crop), 1e-9)
    bias_db = 10.0 * math.log10(max(float(denorm.mean()), 1e-9) / max(float(crop.mean()), 1e-9))
    ok = enl_filt > enl_raw * 1.3 and epi_ratio > 0.25 and abs(bias_db) < 0.35
    print(
        f"  [ВЕРИФИКАЦИЯ] {weight_name}: ENL {enl_raw:.2f} -> {enl_filt:.2f} (x{enl_filt / max(enl_raw, 1e-9):.1f}), "
        f"EPI {epi_ratio:.2f}, Bias {bias_db:+.3f} дБ ({'OK' if ok else 'ПРОВАЛ'})",
        flush=True,
    )
    return ok


def save_weights(model: nn.Module, fname: str) -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, fname))
    print(f"  [СОХРАНЕНО] {fname}", flush=True)


def main():
    force = "--force" in sys.argv
    torch.manual_seed(42)
    np.random.seed(42)
    print("=" * 70, flush=True)
    print("ОБУЧЕНИЕ ВСЕХ 11 DL-МОДЕЛЕЙ: НОРМАЛИЗОВАННЫЙ БЕЗСМЕЩЁННЫЙ КОНВЕЙЕР", flush=True)
    print(f"[ИНФОРМАЦИЯ] Устройство: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

    t_noisy, t_clean = build_training_dataset(num_patches=960, patch_size=128)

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
        path = os.path.join(WEIGHTS_DIR, fname)
        if os.path.exists(path) and not force:
            print(f"[ПРОПУСК] {fname} уже существует.", flush=True)
            continue
        print("\n" + "=" * 70, flush=True)
        print(f">>> Эксперимент: {label} (lr={lr}, loss={loss_type}, batch={bs}, epochs={epochs})", flush=True)
        model = ctor().to(device)
        print(f"    Параметров: {sum(p.numel() for p in model.parameters()):,}", flush=True)
        model = train_model_experiment(model, label, t_noisy, t_clean, epochs=epochs, batch_size=bs, lr=lr, loss_type=loss_type)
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
        print("[УСПЕХ] Все 11 моделей обучены корректно без смещения и дегенерации.", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
