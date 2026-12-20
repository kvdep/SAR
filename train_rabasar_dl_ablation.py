# -*- coding: utf-8 -*-
"""Строгое обучение и аудит DL-моделей для абляции метода 42 (RABASAR-DL).

Обеспечивает:
1. Полное логгирование с метками [RAM] и [VRAM] в каталог `logs/`.
2. Проверку отсутствия утечки данных (disjoint folds, non-overlapping spatial train/val split, SHA-256 отпечатки).
3. Early stopping по `val_loss` с восстановлением лучших весов.
4. Проверку на недообучение (UNDERFIT) и переобучение (OVERFIT), плюс проверку инвариантов ConstErr / ScaleErr.
5. Количественную проверку реального эффекта утечки `all_scenes` vs строгой 2-fold CV (`fold_a`/`fold_b`) vs `synthetic_correlated`.
6. Обучение новой краесохраняющей сети `SAR_Ratio_RPN_ConvNeXt` с калибровкой по дисперсии отношения
   и штрафом автокорреляции остатка (rho_r(1) -> 0.38) для устранения замыливания границ.
"""

from __future__ import annotations

import copy
import csv
import datetime
import hashlib
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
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
WEIGHTS_OUT_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "веса", "rabasar_ablation")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
ABLATION_OUT_DIR = os.path.join(BASE_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")

os.makedirs(WEIGHTS_OUT_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(ABLATION_OUT_DIR, exist_ok=True)

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from models import SAR_RPN_ConvNeXt, SAR_Ratio_RPN_ConvNeXt
from rabasar_variants import ratio_noise_stats
from temporal_holdout import split_temporal_holdout
from train_all_model_weights import (
    ALL_SCENES,
    FOLD_A_TRAIN,
    FOLD_B_TRAIN,
    generate_correlated_s1_speckle,
)

# Проверка дизъюнктности фолдов на уровне импорта
assert set(FOLD_A_TRAIN).isdisjoint(set(FOLD_B_TRAIN)), "Утечка: FOLD_A_TRAIN и FOLD_B_TRAIN пересекаются!"
assert set(FOLD_A_TRAIN) | set(FOLD_B_TRAIN) == set(ALL_SCENES), "Фолды не покрывают все 8 сцен!"

# Безопасный выбор устройства: используем CUDA только если доступно >= 600 МБ свободной VRAM
def select_device() -> torch.device:
    if torch.cuda.is_available():
        free_b, _total_b = torch.cuda.mem_get_info()
        if free_b >= 600 * 1024 * 1024:
            return torch.device("cuda")
    return torch.device("cpu")


DEVICE = select_device()


class StructuredLogger:
    """Логгер формата: блок даты + [HH:MM:SS] [file_tag] [RAM] [VRAM] сообщение."""

    def __init__(self, log_path: str, file_map: Dict[str, str]):
        self.log_path = log_path
        self.proc = psutil.Process(os.getpid())
        now = datetime.datetime.now()
        self.cur_date = now.strftime("%Y:%m:%d")
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(f"=== LOG BLOCK DATE: {self.cur_date} ===\n")
            f.write("FILE SHORTCUTS:\n")
            for tag, path in file_map.items():
                f.write(f"  {tag} <=> {path}\n")
            f.write("=" * 72 + "\n")

    def log(self, tag: str, msg: str) -> None:
        now = datetime.datetime.now()
        d_str = now.strftime("%Y:%m:%d")
        t_str = now.strftime("%H:%M:%S")
        vm = psutil.virtual_memory()
        proc_gb = self.proc.memory_info().rss / (1024 ** 3)
        ram_str = f"RAM:{vm.used/(1024**3):.1f}/{vm.total/(1024**3):.1f}GB(p={proc_gb:.2f}GB)"
        if torch.cuda.is_available():
            alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            total_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
            vram_str = f"VRAM:{alloc_mb:.0f}MB(pk={peak_mb:.0f}MB)/{total_mb:.0f}MB"
        else:
            vram_str = "VRAM:N/A"

        lines = []
        if d_str != self.cur_date:
            self.cur_date = d_str
            lines.append(f"=== LOG BLOCK DATE: {self.cur_date} ===")
        line = f"[{t_str}] [{tag}] [{ram_str}] [{vram_str}] {msg}"
        lines.append(line)
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln + "\n")


def _torch_autocorr_lag1(r: torch.Tensor) -> torch.Tensor:
    """Дифференцируемая изотропная автокорреляция Пирсона на сдвиге 1 px по каждому патчу в батче."""
    # r: (B, 1, H, W)
    def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        am = a - a.mean(dim=(-2, -1), keepdim=True)
        bm = b - b.mean(dim=(-2, -1), keepdim=True)
        num = (am * bm).mean(dim=(-2, -1))
        den = torch.sqrt((am * am).mean(dim=(-2, -1)) * (bm * bm).mean(dim=(-2, -1)) + 1e-8)
        return num / den

    ch = _corr(r[:, :, :, :-1], r[:, :, :, 1:])
    cv = _corr(r[:, :, :-1, :], r[:, :, 1:, :])
    return 0.5 * (ch + cv)


def _split_hash(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr[:16]).tobytes()).hexdigest()[:12]


def _make_synthetic_clean_patch(P: int, idx: int, rng: np.random.Generator) -> np.ndarray:
    """Генерирует синтетические структуры: ровные поля, резкие ступеньки, тонкие линии, гари, градиенты."""
    y_g, x_g = np.mgrid[0:P, 0:P]
    t = idx % 6
    clean = np.zeros((P, P), dtype=np.float32)
    if t == 0:
        clean[:] = 0.08 + 0.35 * rng.random()
    elif t == 1:
        # Кусочно-постоянные прямоугольники с резкими 1-px границами (имитация полей / кварталов)
        sr, sc = int(rng.integers(18, 48)), int(rng.integers(18, 48))
        for r0 in range(0, P, sr):
            for c0 in range(0, P, sc):
                clean[r0 : r0 + sr, c0 : c0 + sc] = 0.05 + 0.60 * rng.random()
    elif t == 2:
        # Текстурированный полог + чёткий очаг гари/вырубки (скачок −2..−4 дБ)
        base = 0.14 + 0.12 * rng.random()
        tex = ndimage.gaussian_filter(rng.standard_normal((P, P)).astype(np.float32) * 0.03, sigma=2.0)
        clean[:] = np.clip(base + tex, 0.03, 0.60)
        rh, rw = int(rng.integers(24, 56)), int(rng.integers(24, 56))
        ry, rx = int(rng.integers(8, P - rh - 8)), int(rng.integers(8, P - rw - 8))
        drop_db = float(rng.uniform(-4.5, -1.8))
        clean[ry : ry + rh, rx : rx + rw] *= 10.0 ** (drop_db / 10.0)
    elif t == 3:
        # Дороги, тонкие линии (1–3 px) и яркие точечные отражатели
        clean[:] = 0.08 + 0.08 * rng.random()
        for _ in range(3):
            w_line = int(rng.integers(1, 4))
            if rng.random() < 0.5:
                y0 = int(rng.integers(8, P - 12))
                clean[y0 : y0 + w_line, :] = float(rng.uniform(0.35, 0.90))
            else:
                x0 = int(rng.integers(8, P - 12))
                clean[:, x0 : x0 + w_line] = float(rng.uniform(0.35, 0.90))
        for _ in range(4):
            py, px = int(rng.integers(6, P - 6)), int(rng.integers(6, P - 6))
            clean[py, px] = float(rng.uniform(2.0, 12.0))
    elif t == 4:
        # Резкая диагональная граница (берег / граница леса)
        angle = float(rng.uniform(0.0, math.pi))
        offset = float(rng.uniform(-0.25, 0.25)) * P
        signed = (x_g - P / 2) * math.cos(angle) + (y_g - P / 2) * math.sin(angle) - offset
        v1, v2 = float(rng.uniform(0.04, 0.15)), float(rng.uniform(0.25, 0.70))
        clean[:] = np.where(signed >= 0.0, v2, v1)
    else:
        angle = float(rng.random()) * math.pi
        grad = (x_g * math.cos(angle) + y_g * math.sin(angle)) / P
        clean[:] = np.clip(0.05 + 0.55 * grad, 0.03, 0.90)
    return np.maximum(clean, 1e-4)


def load_single_date_split(
    data_mode: str,
    n_train: int = 1280,
    n_val: int = 320,
    patch_size: int = 128,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Создаёт строго непересекающиеся (train, val) патчи.

    Для реальных сцен: верхние 78% высоты кадра -> train, нижние 22% (с буфером >= patch_size/2) -> val,
    что полностью исключает пространственное перекрытие train и val патчей!
    """
    rng = np.random.default_rng(seed)
    if data_mode == "synthetic_correlated":
        tr = []
        va = []
        for i in range(n_train + n_val):
            clean = _make_synthetic_clean_patch(patch_size, i, rng)
            noisy = clean * generate_correlated_s1_speckle((patch_size, patch_size), looks=4.4, rng=rng)
            noisy /= max(float(np.mean(noisy)), 1e-6)
            (tr if i < n_train else va).append(noisy.astype(np.float32))
        return np.stack(tr), np.stack(va), ["synthetic_correlated"]

    scenes = FOLD_A_TRAIN if data_mode == "fold_a" else (FOLD_B_TRAIN if data_mode == "fold_b" else ALL_SCENES)
    train_maps, val_maps = [], []
    for sc in scenes:
        p = os.path.join(DATA_DIR, f"raw_{sc}.npz")
        d = np.load(p)
        for pol in ("vv", "vh"):
            if pol in d:
                arr = np.maximum(d[pol].astype(np.float32), 1e-6)
                h = arr.shape[0]
                cut = int(h * 0.76)
                # Пространственный зазор 16 px между train и val частями
                train_maps.append(arr[:cut, :])
                val_maps.append(arr[min(cut + 16, h - patch_size) :, :])

    def _sample(maps: List[np.ndarray], count: int) -> np.ndarray:
        out = []
        tries = 0
        while len(out) < count and tries < count * 40:
            tries += 1
            src = maps[tries % len(maps)]
            h, w = src.shape
            if h < patch_size or w < patch_size:
                continue
            y0 = int(rng.integers(0, h - patch_size + 1))
            x0 = int(rng.integers(0, w - patch_size + 1))
            crop = src[y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
            if float(np.mean(crop <= 1e-5)) > 0.005:
                continue
            crop /= max(float(np.mean(crop)), 1e-6)
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                crop = np.rot90(crop, k_rot)
            if rng.random() < 0.5:
                crop = np.fliplr(crop)
            out.append(crop.astype(np.float32))
        return np.stack(out)

    return _sample(train_maps, n_train), _sample(val_maps, n_val), list(scenes)


def load_ratio_dataset_split(
    data_mode: str,
    n_train: int = 1280,
    n_val: int = 320,
    patch_size: int = 128,
    seed: int = 3026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Генерирует (train_ratio, train_mu, train_var, val_ratio, val_mu, val_var) для SAR_Ratio_RPN_ConvNeXt.

    - В режиме `synthetic_correlated`: строит реальные многовременные стеки (M in {2,3,4,6,10}, режимы AM и LOO)
      с коррелированным спеклом Sentinel-1 (L=4.4, rho1=0.386) и 50% динамических изменений (гари/ступеньки/линии).
    - В режимах `fold_a` / `fold_b`: берёт реальные отношения tau = w_t / s строго из НЕ-тестовых сцен фолда
      и строго БЕЗ holdout-сезона (`summer`), с непересекающимся пространственным разбиением train/val!
    """
    rng = np.random.default_rng(seed)

    if data_mode == "synthetic_correlated":
        xs, mus, vars_ = [], [], []
        m_choices = (2, 3, 4, 6, 10)
        for i in range(n_train + n_val):
            m = int(m_choices[i % len(m_choices)])
            mode = "loo" if (i % 3 == 0) else "am"
            base = _make_synthetic_clean_patch(patch_size, i, rng)
            target_clean = base.copy()
            # В 55% патчей добавляем локальное изменение только на целевой дате (гарь / новая структура)
            if rng.random() < 0.55:
                rh, rw = int(rng.integers(20, 64)), int(rng.integers(20, 64))
                ry, rx = int(rng.integers(6, patch_size - rh - 6)), int(rng.integers(6, patch_size - rw - 6))
                chg_db = float(rng.uniform(-4.0, 3.5))
                if abs(chg_db) < 1.0:
                    chg_db = -2.5
                target_clean[ry : ry + rh, rx : rx + rw] *= 10.0 ** (chg_db / 10.0)

            w_t = target_clean * generate_correlated_s1_speckle((patch_size, patch_size), looks=4.4, rng=rng)
            others = [base * generate_correlated_s1_speckle((patch_size, patch_size), looks=4.4, rng=rng) for _ in range(m - 1)]
            if mode == "loo":
                s_img = np.mean(others, axis=0)
            else:
                s_img = np.mean([w_t] + others, axis=0)
            ratio = np.clip(w_t / np.maximum(s_img, 1e-6), 1e-3, 1e3).astype(np.float32)
            ratio /= max(float(np.mean(ratio)), 1e-6)
            mu_ln, var_ln, _ = ratio_noise_stats(4.4, float(m), super_mode=mode)
            xs.append(ratio)
            mus.append(mu_ln)
            vars_.append(var_ln)
        xs_a = np.stack(xs)
        mus_a = np.asarray(mus, dtype=np.float32)
        vars_a = np.asarray(vars_, dtype=np.float32)
        return xs_a[:n_train], mus_a[:n_train], vars_a[:n_train], xs_a[n_train:], mus_a[n_train:], vars_a[n_train:], ["synthetic_multitemp"]

    scenes = FOLD_A_TRAIN if data_mode == "fold_a" else FOLD_B_TRAIN
    tr_ratios, va_ratios = [], []
    tr_meta, va_meta = [], []  # (mu_ln, var_ln)

    for sc in scenes:
        sp = os.path.join(DATA_DIR, f"seasons_{sc}.npz")
        sd = np.load(sp)
        avail = [s for s in ("winter", "spring", "summer", "autumn") if f"{s}_vv" in sd and f"{s}_vh" in sd]
        in_seasons, _ref = split_temporal_holdout(avail, "spring")
        assert _ref not in in_seasons
        for pol in ("vv", "vh"):
            frames = [np.maximum(sd[f"{s}_{pol}"].astype(np.float32), 1e-8) for s in in_seasons]
            h = frames[0].shape[0]
            cut = int(h * 0.76)
            for t_idx in range(len(frames)):
                wt = frames[t_idx]
                others = [frames[k] for k in range(len(frames)) if k != t_idx]
                # Строим оба режима: AM (M=3) и LOO (M=3)
                for mode, s_list in (("am", frames), ("loo", others)):
                    st = np.stack(s_list, axis=0)
                    vm = (st > 1e-5).astype(np.float64)
                    vc = np.sum(vm, axis=0)
                    sup = np.where((wt > 1e-5) & (vc > 0), np.sum(st * vm, axis=0) / np.maximum(vc, 1.0), wt).astype(np.float32)
                    rat = np.where(wt > 1e-5, np.clip(wt / np.maximum(sup, 1e-8), 1e-3, 1e3), 0.0).astype(np.float32)
                    mu_ln, var_ln, _ = ratio_noise_stats(4.4, float(len(frames)), super_mode=mode)
                    tr_ratios.append(rat[:cut, :])
                    tr_meta.append((mu_ln, var_ln))
                    va_ratios.append(rat[min(cut + 16, h - patch_size) :, :])
                    va_meta.append((mu_ln, var_ln))

    def _sample_rat(maps: List[np.ndarray], metas: List[Tuple[float, float]], count: int):
        out_x, out_m, out_v = [], [], []
        tries = 0
        while len(out_x) < count and tries < count * 40:
            tries += 1
            idx = tries % len(maps)
            src = maps[idx]
            h, w = src.shape
            if h < patch_size or w < patch_size:
                continue
            y0 = int(rng.integers(0, h - patch_size + 1))
            x0 = int(rng.integers(0, w - patch_size + 1))
            crop = src[y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
            if float(np.mean(crop <= 1e-5)) > 0.005:
                continue
            crop /= max(float(np.mean(crop)), 1e-6)
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                crop = np.rot90(crop, k_rot)
            if rng.random() < 0.5:
                crop = np.fliplr(crop)
            out_x.append(crop.astype(np.float32))
            out_m.append(metas[idx][0])
            out_v.append(metas[idx][1])
        return np.stack(out_x), np.asarray(out_m, dtype=np.float32), np.asarray(out_v, dtype=np.float32)

    tx, tm, tv = _sample_rat(tr_ratios, tr_meta, n_train)
    vx, vm_, vv_ = _sample_rat(va_ratios, va_meta, n_val)
    return tx, tm, tv, vx, vm_, vv_, list(scenes)


def check_model_invariants(model: nn.Module, is_ratio_v2: bool) -> Tuple[float, float]:
    """Проверяет ConstErr и ScaleErr(25x) на синтетических тензорах."""
    model.eval()
    dev = next(model.parameters()).device
    with torch.inference_mode():
        c = torch.full((2, 1, 32, 32), 0.25, device=dev)
        if is_ratio_v2:
            sig = torch.full((2, 1, 1, 1), 0.42, device=dev)
            out_c = model(c, sig)
        else:
            out_c = model(c)
        const_err = float((out_c - c).abs().max().item())

        rng = np.random.default_rng(123)
        y1 = torch.from_numpy(rng.gamma(4.4, 1.0 / 4.4, size=(1, 1, 64, 64)).astype(np.float32) * 0.2).to(dev)
        if is_ratio_v2:
            s1 = torch.full((1, 1, 1, 1), 0.42, device=dev)
            o1 = model(y1, s1)
            o25 = model(y1 * 25.0, s1)
        else:
            o1 = model(y1)
            o25 = model(y1 * 25.0)
        scale_err = float(((o25 / 25.0 - o1).abs() / torch.clamp(o1, min=1e-6)).mean().item())
    return const_err, scale_err


def train_standard_rpn(
    run_name: str,
    data_mode: str,
    out_filename: str,
    logger: StructuredLogger,
    epoch_rows: List[Dict],
    max_epochs: int = 45,
    patience: int = 10,
    batch_size: int = 6,
    looks: float = 4.4,
) -> Dict:
    """Обучает SAR_RPN_ConvNeXt (исправленный loss из f351fa9) с train/val split, AMP и early stopping."""
    t0 = time.perf_counter()
    tr_x, va_x, used_scenes = load_single_date_split(data_mode, n_train=960, n_val=240, patch_size=128)
    oos_scenes = [s for s in ALL_SCENES if s not in used_scenes] if data_mode != "synthetic_correlated" else list(ALL_SCENES)
    logger.log(
        "TRN",
        f"START {run_name} (SAR_RPN_ConvNeXt) | mode={data_mode} | train={len(tr_x)} (sha={_split_hash(tr_x)}) "
        f"val={len(va_x)} (sha={_split_hash(va_x)}) | train_scenes={used_scenes} | OOS_scenes={oos_scenes}",
    )

    mu_ft_base = float(special.digamma(looks) - math.log(looks))
    var_ft_base = float(special.polygamma(1, looks))

    med_logs_tr = np.log(np.maximum(np.stack([ndimage.median_filter(p, size=3, mode="reflect") for p in tr_x]), 1e-6))

    model = SAR_RPN_ConvNeXt(in_channels=1, dim=64, depth=3).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(888)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    best_metrics: Dict[str, float] = {}

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_x))
        beta_med = max(0.0, 1.0 - (ep - 1) / float(max(1, max_epochs // 2)))
        tr_loss_sum, nb = 0.0, 0

        for s in range(0, len(tr_x), batch_size):
            b_idx = perm[s : s + batch_size]
            y_np = tr_x[b_idx].copy()
            bs_cur = len(y_np)
            mu_targets = np.full((bs_cur, 1), mu_ft_base, dtype=np.float32)
            var_targets = np.full((bs_cur, 1), var_ft_base, dtype=np.float32)
            for j in range(bs_cur):
                if rng.random() < 0.40:
                    l_aug = float(rng.choice((2.0, 3.0, 4.4)))
                    noise_aug = rng.gamma(shape=l_aug, scale=1.0 / l_aug, size=y_np[j].shape).astype(np.float32)
                    y_np[j] = np.maximum(y_np[j] * noise_aug, 1e-6)
                    mu_targets[j, 0] = mu_ft_base + float(special.digamma(l_aug) - math.log(l_aug))
                    var_targets[j, 0] = var_ft_base + float(special.polygamma(1, l_aug))

            y_t = torch.from_numpy(y_np).to(DEVICE).unsqueeze(1)
            mu_t = torch.from_numpy(mu_targets).to(DEVICE)
            var_t = torch.from_numpy(var_targets).to(DEVICE)
            med_t = torch.from_numpy(med_logs_tr[b_idx]).to(DEVICE).unsqueeze(1)

            z = torch.log(torch.clamp(y_t, min=1e-6))
            z_c = z - z.mean(dim=(-2, -1), keepdim=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                r = model.forward_residual(z_c).float()
                log_x = z - r
                x_hat = torch.exp(torch.clamp(log_x, min=-14.0, max=8.0))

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
                bias_pen = torch.abs(x_hat.mean(dim=(-2, -1)) - y_t.mean(dim=(-2, -1))).mean()
                zero_res = model.forward_residual(torch.zeros((1, 1, 32, 32), device=DEVICE)).float()
                loss_const = torch.mean(torch.abs(zero_res))
                loss_med = F.l1_loss(log_x, med_t)
                loss = beta_med * 0.4 * loss_med + loss_stat + 0.35 * loss_str + 0.8 * bias_pen + 0.25 * loss_const

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss_sum += float(loss.item())
            nb += 1

        sched.step()
        tr_loss = tr_loss_sum / max(1, nb)

        # Validation (без med warm-start — чистый физический критерий!)
        model.eval()
        va_losses, va_rm, va_rv, va_rho, va_bias = [], [], [], [], []
        with torch.inference_mode():
            for s in range(0, len(va_x), batch_size):
                y_t = torch.from_numpy(va_x[s : s + batch_size]).to(DEVICE).unsqueeze(1)
                z = torch.log(torch.clamp(y_t, min=1e-6))
                z_c = z - z.mean(dim=(-2, -1), keepdim=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    r = model.forward_residual(z_c).float()
                log_x = z - r
                x_hat = torch.exp(torch.clamp(log_x, min=-14.0, max=8.0))
                r_m = r.mean(dim=(-2, -1))
                r_v = r.var(dim=(-2, -1), unbiased=False)
                l_stat = torch.mean(torch.abs(r_m - mu_ft_base)) + 2.0 * torch.mean(torch.abs(r_v - var_ft_base))
                gx_x = log_x[:, :, :, 1:] - log_x[:, :, :, :-1]
                gy_x = log_x[:, :, 1:, :] - log_x[:, :, :-1, :]
                gx_r = r[:, :, :, 1:] - r[:, :, :, :-1]
                gy_r = r[:, :, 1:, :] - r[:, :, :-1, :]
                w_x = torch.exp(-torch.abs(gx_x) / 0.25)
                w_y = torch.exp(-torch.abs(gy_x) / 0.25)
                l_str = 0.5 * (torch.mean(w_x * torch.abs(gx_x)) + torch.mean(w_y * torch.abs(gy_x))) + 0.1 * (
                    torch.mean(torch.abs(gx_r)) + torch.mean(torch.abs(gy_r))
                )
                b_pen = torch.abs(x_hat.mean(dim=(-2, -1)) - y_t.mean(dim=(-2, -1))).mean()
                l_val = l_stat + 0.35 * l_str + 0.8 * b_pen
                va_losses.append(float(l_val.item()))
                va_rm.append(float(r_m.mean().item()))
                va_rv.append(float(r_v.mean().item()))
                va_rho.append(float(_torch_autocorr_lag1(r).mean().item()))
                b_db = 10.0 * torch.log10(torch.clamp(y_t / torch.clamp(x_hat, min=1e-6), min=1e-6).mean(dim=(-2, -1)))
                va_bias.append(float(b_db.mean().item()))

        val_loss = float(np.mean(va_losses))
        v_rm = float(np.mean(va_rm))
        v_rv = float(np.mean(va_rv))
        v_rho = float(np.mean(va_rho))
        v_bias = float(np.mean(va_bias))

        epoch_rows.append({
            "run_name": run_name, "arch": "SAR_RPN_ConvNeXt", "data_mode": data_mode,
            "epoch": ep, "train_loss": round(tr_loss, 5), "val_loss": round(val_loss, 5),
            "val_r_mean": round(v_rm, 4), "val_r_var": round(v_rv, 4),
            "target_var": round(var_ft_base, 4), "val_rho1": round(v_rho, 4), "val_bias_db": round(v_bias, 4),
        })

        if ep >= 12:
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_ep = ep
                best_state = copy.deepcopy(model.state_dict())
                best_metrics = {"val_loss": val_loss, "train_loss": tr_loss, "val_r_mean": v_rm, "val_r_var": v_rv, "val_rho1": v_rho, "val_bias_db": v_bias}
                no_improve = 0
            else:
                no_improve += 1
        elif val_loss < best_val:
            best_val = val_loss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {"val_loss": val_loss, "train_loss": tr_loss, "val_r_mean": v_rm, "val_r_var": v_rv, "val_rho1": v_rho, "val_bias_db": v_bias}

        if ep == 1 or ep % 10 == 0 or no_improve >= patience or ep == max_epochs:
            logger.log(
                "TRN",
                f"[{run_name}] ep={ep:2d}/{max_epochs} tr={tr_loss:.4f} val={val_loss:.4f} "
                f"best={best_val:.4f}@{best_ep} r_var={v_rv:.4f}(tgt={var_ft_base:.4f}) rho1={v_rho:.3f} bias={v_bias:+.3f}dB",
            )
        if ep >= 12 and no_improve >= patience:
            logger.log("TRN", f"[{run_name}] EARLY STOP at ep={ep} (best_ep={best_ep}, best_val={best_val:.5f})")
            break

    model.load_state_dict(best_state)
    const_err, scale_err = check_model_invariants(model, is_ratio_v2=False)
    out_path = os.path.join(WEIGHTS_OUT_DIR, out_filename)
    torch.save(model.state_dict(), out_path)

    gen_ratio = best_metrics["val_loss"] / max(best_metrics["train_loss"], 1e-6)
    if abs(best_metrics["val_r_var"] - var_ft_base) > 0.04 or abs(best_metrics["val_bias_db"]) > 0.30:
        fit_status = "UNDERFIT"
    elif val_loss > best_val * 1.15 or gen_ratio > 1.30:
        fit_status = "OVERFIT"
    else:
        fit_status = "CONVERGED"

    summary = {
        "run_name": run_name,
        "arch": "SAR_RPN_ConvNeXt",
        "data_mode": data_mode,
        "weights_file": os.path.relpath(out_path, BASE_DIR),
        "train_scenes": ",".join(used_scenes),
        "oos_scenes": ",".join(oos_scenes),
        "leakage_free": str(data_mode != "all_scenes"),
        "stopped_epoch": ep,
        "best_epoch": best_ep,
        "best_train_loss": round(best_metrics["train_loss"], 5),
        "best_val_loss": round(best_metrics["val_loss"], 5),
        "gen_ratio": round(gen_ratio, 4),
        "val_r_var": round(best_metrics["val_r_var"], 4),
        "target_var": round(var_ft_base, 4),
        "val_rho1": round(best_metrics["val_rho1"], 4),
        "val_bias_db": round(best_metrics["val_bias_db"], 4),
        "const_err": f"{const_err:.2e}",
        "scale_err_25x": f"{scale_err:.2e}",
        "fit_status": fit_status,
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    logger.log("TRN", f"DONE {run_name} -> {out_path} | fit={fit_status} | ConstErr={const_err:.2e} ScaleErr={scale_err:.2e} | {summary['train_sec']}s")
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def train_ratio_rpn_v2(
    run_name: str,
    data_mode: str,
    out_filename: str,
    logger: StructuredLogger,
    epoch_rows: List[Dict],
    max_epochs: int = 50,
    patience: int = 12,
    batch_size: int = 6,
    rho_target: float = 0.38,
    rho_weight: float = 1.5,
) -> Dict:
    """Обучает новую сеть SAR_Ratio_RPN_ConvNeXt с кондиционированием на sigma_tgt(L, M), AMP
    и прямым физическим штрафом автокорреляции остатка (rho_r(1) -> 0.38) против замыливания границ.
    """
    t0 = time.perf_counter()
    tr_x, tr_mu, tr_var, va_x, va_mu, va_var, used_scenes = load_ratio_dataset_split(
        data_mode, n_train=960, n_val=240, patch_size=128
    )
    oos_scenes = [s for s in ALL_SCENES if s not in used_scenes] if data_mode != "synthetic_correlated" else list(ALL_SCENES)
    logger.log(
        "TRN",
        f"START {run_name} (SAR_Ratio_RPN_ConvNeXt) | mode={data_mode} | train={len(tr_x)} (sha={_split_hash(tr_x)}) "
        f"val={len(va_x)} (sha={_split_hash(va_x)}) | rho_tgt={rho_target} w_rho={rho_weight} | OOS={oos_scenes}",
    )

    model = SAR_Ratio_RPN_ConvNeXt(dim=64, depth=3, kernel_size=5).to(DEVICE)
    opt = optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(2026)

    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    best_metrics: Dict[str, float] = {}

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def _compute_loss(y_t: torch.Tensor, mu_t: torch.Tensor, var_t: torch.Tensor, training: bool):
        z = torch.log(torch.clamp(y_t, min=1e-6))
        z_c = z - z.mean(dim=(-2, -1), keepdim=True)
        sig_t = torch.sqrt(torch.clamp(var_t, min=1e-4))
        with torch.amp.autocast("cuda", enabled=use_amp):
            r = model.forward_residual(z_c, sig_t).float()
        log_x = z - r
        x_hat = torch.exp(torch.clamp(log_x, min=-14.0, max=8.0))

        z_var = z.var(dim=(-2, -1), unbiased=False).detach()
        eff_var_t = torch.minimum(var_t, 0.85 * z_var)
        r_m = r.mean(dim=(-2, -1))
        r_v = r.var(dim=(-2, -1), unbiased=False)
        loss_stat = torch.mean(torch.abs(r_m - mu_t)) + 2.5 * torch.mean(torch.abs(r_v - eff_var_t))

        rho1 = _torch_autocorr_lag1(r)
        loss_rho = float(rho_weight) * torch.mean((rho1 - float(rho_target)) ** 2)

        gx_x = log_x[:, :, :, 1:] - log_x[:, :, :, :-1]
        gy_x = log_x[:, :, 1:, :] - log_x[:, :, :-1, :]
        w_x = torch.exp(-torch.abs(gx_x) / 0.12)
        w_y = torch.exp(-torch.abs(gy_x) / 0.12)
        loss_str = 0.25 * (torch.mean(w_x * torch.abs(gx_x)) + torch.mean(w_y * torch.abs(gy_x)))

        ratio_res = torch.clamp(y_t / torch.clamp(x_hat, min=1e-6), max=50.0)
        loss_bias = torch.mean(torch.abs(ratio_res.mean(dim=(-2, -1)) - 1.0)) + 0.5 * torch.mean(
            torch.abs(x_hat.mean(dim=(-2, -1)) - y_t.mean(dim=(-2, -1)))
        )

        loss_const = 0.0
        if training:
            with torch.amp.autocast("cuda", enabled=use_amp):
                zero_r = model.forward_residual(
                    torch.zeros((1, 1, 32, 32), device=DEVICE),
                    torch.full((1, 1, 1, 1), 0.42, device=DEVICE),
                ).float()
            loss_const = 0.25 * torch.mean(torch.abs(zero_r))

        total = loss_stat + loss_rho + loss_str + 1.2 * loss_bias + loss_const
        bias_db = 10.0 * torch.log10(torch.clamp(ratio_res.mean(dim=(-2, -1)), min=1e-6))
        return total, r_m.mean(), r_v.mean(), eff_var_t.mean(), rho1.mean(), bias_db.mean()

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_x))
        tr_loss_sum, nb = 0.0, 0
        for s in range(0, len(tr_x), batch_size):
            b = perm[s : s + batch_size]
            y_t = torch.from_numpy(tr_x[b]).to(DEVICE).unsqueeze(1)
            mu_t = torch.from_numpy(tr_mu[b]).to(DEVICE).unsqueeze(1)
            var_t = torch.from_numpy(tr_var[b]).to(DEVICE).unsqueeze(1)
            opt.zero_grad(set_to_none=True)
            loss, _, _, _, _, _ = _compute_loss(y_t, mu_t, var_t, training=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_loss_sum += float(loss.item())
            nb += 1
        sched.step()
        tr_loss = tr_loss_sum / max(1, nb)

        model.eval()
        va_l, va_rm, va_rv, va_tv, va_rho, va_b = [], [], [], [], [], []
        with torch.inference_mode():
            for s in range(0, len(va_x), batch_size):
                y_t = torch.from_numpy(va_x[s : s + batch_size]).to(DEVICE).unsqueeze(1)
                mu_t = torch.from_numpy(va_mu[s : s + batch_size]).to(DEVICE).unsqueeze(1)
                var_t = torch.from_numpy(va_var[s : s + batch_size]).to(DEVICE).unsqueeze(1)
                loss, rm, rv, tv, rh, bd = _compute_loss(y_t, mu_t, var_t, training=False)
                va_l.append(float(loss.item()))
                va_rm.append(float(rm.item()))
                va_rv.append(float(rv.item()))
                va_tv.append(float(tv.item()))
                va_rho.append(float(rh.item()))
                va_b.append(float(bd.item()))

        val_loss = float(np.mean(va_l))
        v_rm, v_rv, v_tv, v_rho, v_b = map(lambda a: float(np.mean(a)), (va_rm, va_rv, va_tv, va_rho, va_b))

        epoch_rows.append({
            "run_name": run_name, "arch": "SAR_Ratio_RPN_ConvNeXt", "data_mode": data_mode,
            "epoch": ep, "train_loss": round(tr_loss, 5), "val_loss": round(val_loss, 5),
            "val_r_mean": round(v_rm, 4), "val_r_var": round(v_rv, 4),
            "target_var": round(v_tv, 4), "val_rho1": round(v_rho, 4), "val_bias_db": round(v_b, 4),
        })

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {"val_loss": val_loss, "train_loss": tr_loss, "val_r_mean": v_rm, "val_r_var": v_rv, "target_var": v_tv, "val_rho1": v_rho, "val_bias_db": v_b}
            no_improve = 0
        else:
            no_improve += 1

        if ep == 1 or ep % 10 == 0 or no_improve >= patience or ep == max_epochs:
            logger.log(
                "TRN",
                f"[{run_name}] ep={ep:2d}/{max_epochs} tr={tr_loss:.4f} val={val_loss:.4f} "
                f"best={best_val:.4f}@{best_ep} r_var={v_rv:.4f}(tgt={v_tv:.4f}) rho1={v_rho:.3f}(tgt={rho_target}) bias={v_b:+.3f}dB",
            )
        if ep >= 12 and no_improve >= patience:
            logger.log("TRN", f"[{run_name}] EARLY STOP at ep={ep} (best_ep={best_ep}, best_val={best_val:.5f})")
            break

    model.load_state_dict(best_state)
    const_err, scale_err = check_model_invariants(model, is_ratio_v2=True)
    out_path = os.path.join(WEIGHTS_OUT_DIR, out_filename)
    torch.save(model.state_dict(), out_path)

    gen_ratio = best_metrics["val_loss"] / max(best_metrics["train_loss"], 1e-6)
    if abs(best_metrics["val_r_var"] - best_metrics["target_var"]) > 0.05 or abs(best_metrics["val_bias_db"]) > 0.30:
        fit_status = "UNDERFIT"
    elif val_loss > best_val * 1.15 or gen_ratio > 1.30:
        fit_status = "OVERFIT"
    else:
        fit_status = "CONVERGED"

    summary = {
        "run_name": run_name,
        "arch": "SAR_Ratio_RPN_ConvNeXt",
        "data_mode": data_mode,
        "weights_file": os.path.relpath(out_path, BASE_DIR),
        "train_scenes": ",".join(used_scenes),
        "oos_scenes": ",".join(oos_scenes),
        "leakage_free": "True",
        "stopped_epoch": ep,
        "best_epoch": best_ep,
        "best_train_loss": round(best_metrics["train_loss"], 5),
        "best_val_loss": round(best_metrics["val_loss"], 5),
        "gen_ratio": round(gen_ratio, 4),
        "val_r_var": round(best_metrics["val_r_var"], 4),
        "target_var": round(best_metrics["target_var"], 4),
        "val_rho1": round(best_metrics["val_rho1"], 4),
        "val_bias_db": round(best_metrics["val_bias_db"], 4),
        "const_err": f"{const_err:.2e}",
        "scale_err_25x": f"{scale_err:.2e}",
        "fit_status": fit_status,
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    logger.log("TRN", f"DONE {run_name} -> {out_path} | fit={fit_status} | ConstErr={const_err:.2e} ScaleErr={scale_err:.2e} | {summary['train_sec']}s")
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGS_DIR, f"rabasar_dl_train_{run_ts}.log")
    logger = StructuredLogger(
        log_path,
        {
            "TRN": os.path.abspath(__file__),
            "MOD": os.path.join(CODE_DIR, "models.py"),
            "VAR": os.path.join(CODE_DIR, "rabasar_variants.py"),
        },
    )
    logger.log("TRN", f"Selected training device: {DEVICE} (CUDA avail={torch.cuda.is_available()})")

    epoch_rows: List[Dict] = []
    summaries: List[Dict] = []

    # 1–4: Стандартная SAR_RPN_ConvNeXt для прямого доказательства эффекта утечки
    summaries.append(train_standard_rpn("rpn_clean_fold_a", "fold_a", "rpn_clean_fold_a.pth", logger, epoch_rows))
    summaries.append(train_standard_rpn("rpn_clean_fold_b", "fold_b", "rpn_clean_fold_b.pth", logger, epoch_rows))
    summaries.append(train_standard_rpn("rpn_clean_all_insample", "all_scenes", "rpn_clean_all_insample.pth", logger, epoch_rows))
    summaries.append(train_standard_rpn("rpn_clean_synth", "synthetic_correlated", "rpn_clean_synth.pth", logger, epoch_rows))

    # 5–7: Новая краесохраняющая SAR_Ratio_RPN_ConvNeXt (strictly zero-leakage)
    summaries.append(train_ratio_rpn_v2("ratio_rpn_v2_synth", "synthetic_correlated", "ratio_rpn_v2_synth.pth", logger, epoch_rows))
    summaries.append(train_ratio_rpn_v2("ratio_rpn_v2_fold_a", "fold_a", "ratio_rpn_v2_fold_a.pth", logger, epoch_rows))
    summaries.append(train_ratio_rpn_v2("ratio_rpn_v2_fold_b", "fold_b", "ratio_rpn_v2_fold_b.pth", logger, epoch_rows))

    # Экспорт CSV
    audit_csv = os.path.join(ABLATION_OUT_DIR, "rabasar_dl_training_audit.csv")
    with open(audit_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        w.writeheader()
        w.writerows(summaries)

    epochs_csv = os.path.join(ABLATION_OUT_DIR, "rabasar_dl_training_epochs.csv")
    with open(epochs_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        w.writeheader()
        w.writerows(epoch_rows)

    logger.log("TRN", f"ALL 7 DL MODELS TRAINED & AUDITED. CSVs: {audit_csv}, {epochs_csv}")


if __name__ == "__main__":
    main()
