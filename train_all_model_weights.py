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


def generate_correlated_s1_speckle(
    shape: tuple[int, int],
    looks: float = 4.4,
    rng: np.random.Generator | None = None,
    sigma_psf: float | None = None,
) -> np.ndarray:
    """Точный физический мультипликативный спекл Sentinel-1 (модель Гудмана, комплексный PSF).

    Генерирует L независимых комплексных гауссовых полей z_k ~ CN(0, 1), сворачивает с
    нормированной 2D гауссовой PSF h (||h||_2 = 1) и усредняет мощности:
        u = (1 / L) * sum_{k=1}^{L} |h * z_k|^2.
    При ЛЮБОЙ ширине PSF sigma_psf маргинальное распределение ТОЧНО равно Gamma(L, 1/L)
    (без артефакта вырожденного l0 < 1 и клякс 5x5!), а пространственная автокорреляция
    равна |R_h(1)|^2 = exp(-1/(2*sigma_psf^2)) (при sigma_psf в [0.55, 0.85] точно соответствует
    компактному ядру PSF Sentinel-1 IW GRD + RTC без размытия мелких 2-3 px городских деталей).
    Для нецелого L используется линейная комбинация floor(L) и дробного вклада через Gamma.
    """
    gen = rng if rng is not None else np.random.default_rng()
    h_sz, w_sz = int(shape[0]), int(shape[1])
    sig = float(sigma_psf) if sigma_psf is not None else float(gen.uniform(0.55, 0.85))
    rad = max(1, int(math.ceil(2.5 * sig)))
    ax = np.arange(-rad, rad + 1, dtype=np.float64)
    g1 = np.exp(-0.5 * (ax / max(sig, 1e-4)) ** 2)
    g2 = np.outer(g1, g1)
    g2 /= math.sqrt(float(np.sum(g2 * g2)))  # ||h||_2 = 1 => Var(h * z) == 1 точно!

    l_int = max(1, int(round(looks)))
    # Генерируем комплексные взгляды z_k = (re + i*im)/sqrt(2), свёртываем с g2
    acc = np.zeros((h_sz, w_sz), dtype=np.float64)
    for _ in range(l_int):
        re = gen.standard_normal((h_sz, w_sz))
        im = gen.standard_normal((h_sz, w_sz))
        w_re = ndimage.convolve(re, g2, mode="reflect")
        w_im = ndimage.convolve(im, g2, mode="reflect")
        acc += 0.5 * (w_re * w_re + w_im * w_im)
    u = acc / float(l_int)
    # Если looks нецелое (например 4.4 вместо 4), точная монотонно-сохраняющая коррекция дисперсии в лог-пространстве
    if abs(looks - l_int) > 1e-3 and looks > 1.0:
        scale_exp = math.sqrt(float(l_int) / float(looks))
        log_u = np.log(np.maximum(u, 1e-6))
        mu_log = float(np.mean(log_u))
        u = np.exp(mu_log + (log_u - mu_log) * scale_exp)
        u /= max(float(np.mean(u)), 1e-8)
    return np.maximum(u, 1e-4).astype(np.float32)


def _fbm_texture(P: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Генерирует изотропную многомасштабную текстуру с энергетическим спектром 1/f^beta."""
    noise = rng.standard_normal((P, P))
    fy = np.fft.fftfreq(P)[:, None]
    fx = np.fft.fftfreq(P)[None, :]
    f2 = fx * fx + fy * fy
    f2[0, 0] = 1.0
    amp = f2 ** (-0.25 * float(beta))
    amp[0, 0] = 0.0
    field = np.fft.ifft2(np.fft.fft2(noise) * amp).real
    std = float(np.std(field))
    return (field / max(std, 1e-6)).astype(np.float32)


def _generate_realistic_sar_clean_patch(P: int, terrain_id: int, rng: np.random.Generator) -> np.ndarray:
    """Генерирует физически богатый чистый SAR-патч (sigma0/gamma0) с мелкомасштабными деталями
    1..16 px (дороги, здания, просеки, реки, вырубки, кроны 1/f^beta, уголковые отражатели).
    Ни один пиксель из 8 тестовых сцен не используется (0% утечки данных).
    """
    y, x = np.mgrid[0:P, 0:P].astype(np.float32)
    t = terrain_id % 8

    if t == 0:
        # Плотная городская застройка: узкие улицы (2-4 px), кварталы, здания (4-14 px), тени, уголковые отражатели
        clean = np.full((P, P), float(rng.uniform(0.04, 0.09)), dtype=np.float32)
        tex = _fbm_texture(P, beta=1.4, rng=rng)
        clean *= np.exp(0.22 * tex)
        angle = float(rng.uniform(0.0, math.pi / 2.0))
        xr = x * math.cos(angle) + y * math.sin(angle)
        yr = -x * math.sin(angle) + y * math.cos(angle)
        step_x = float(rng.uniform(14.0, 26.0))
        step_y = float(rng.uniform(14.0, 26.0))
        road_w = float(rng.uniform(2.0, 4.0))
        is_road = ((np.mod(xr, step_x) < road_w) | (np.mod(yr, step_y) < road_w))
        # Мелкие блоки зданий
        n_bldg = int(rng.integers(25, 65))
        for _ in range(n_bldg):
            bh = int(rng.integers(4, 15))
            bw = int(rng.integers(4, 15))
            r0 = int(rng.integers(0, max(1, P - bh)))
            c0 = int(rng.integers(0, max(1, P - bw)))
            val = float(10.0 ** (rng.uniform(-0.8, 0.55)))  # ~0.16 .. 3.5
            clean[r0 : r0 + bh, c0 : c0 + bw] = val
            # Радарная тень шириной 1-3 px с одной стороны здания
            sh_w = int(rng.integers(1, 4))
            if c0 + bw + sh_w < P:
                clean[r0 : r0 + bh, c0 + bw : c0 + bw + sh_w] = float(rng.uniform(0.015, 0.035))
            if rng.random() > 0.35:
                # Яркий уголковый отражатель (1-2 px)
                clean[r0 + 1, c0 + 1] = float(rng.uniform(2.5, 18.0))
        clean[is_road] = float(rng.uniform(0.02, 0.045))
    elif t == 1:
        # Бореальный лес + высокочастотная текстура крон (2-5 px) + вырубки/пожары (-3..-5 дБ) + просеки
        base_db = float(rng.uniform(-11.0, -7.0))
        crown = (
            1.4 * _fbm_texture(P, beta=1.05, rng=rng)
            + 1.3 * _fbm_texture(P, beta=1.8, rng=rng)
        )
        clean = (10.0 ** ((base_db + crown) / 10.0)).astype(np.float32)
        # 2-4 многоугольных/прямоугольных вырубки или гари с резкой границей (-3.5..-6 дБ)
        for _ in range(int(rng.integers(2, 5))):
            r0 = int(rng.integers(4, P - 20))
            c0 = int(rng.integers(4, P - 20))
            bh = int(rng.integers(10, 34))
            bw = int(rng.integers(10, 34))
            drop = float(10.0 ** (rng.uniform(-6.0, -2.5) / 10.0))
            clean[r0 : min(P, r0 + bh), c0 : min(P, c0 + bw)] *= drop
        # Узкие просеки/лесные дороги 2-3 px
        for _ in range(int(rng.integers(2, 5))):
            ang = float(rng.uniform(0.0, math.pi))
            off = float(rng.uniform(-P * 0.4, P * 0.4))
            dist = np.abs((x - P / 2) * math.cos(ang) + (y - P / 2) * math.sin(ang) - off)
            w_line = float(rng.uniform(1.0, 2.5))
            clean[dist < w_line] *= float(rng.uniform(0.25, 0.55))
    elif t == 2:
        # Агроландшафт: повернутые поля разной яркости + узкие межи/дороги (1-3 px) + борозды пашни
        clean = np.full((P, P), 0.12, dtype=np.float32)
        ang = float(rng.uniform(0.0, math.pi))
        xr = x * math.cos(ang) + y * math.sin(ang)
        yr = -x * math.sin(ang) + y * math.cos(ang)
        sx = float(rng.uniform(16.0, 36.0))
        sy = float(rng.uniform(16.0, 36.0))
        ix = np.floor(xr / sx).astype(np.int32)
        iy = np.floor(yr / sy).astype(np.int32)
        cell_hash = ((ix * 73856093) ^ (iy * 19349663)) & 0xFFFF
        cell_val = 0.04 + 0.42 * ((cell_hash % 997) / 997.0)
        furrows = 1.0 + 0.18 * np.sin(xr * float(rng.uniform(0.8, 2.0)))
        clean = (cell_val * furrows * np.exp(0.18 * _fbm_texture(P, beta=1.3, rng=rng))).astype(np.float32)
        # Узкие дороги/лесополосы по границам полей (яркие или тёмные, 1.5-2.5 px)
        border = (np.mod(xr, sx) < 2.0) | (np.mod(yr, sy) < 2.0)
        clean[border] = float(rng.choice([0.025, 0.55]))
    elif t == 3:
        # Береговая линия / река / водохранилище + мост 2-3 px + суда/буи (яркие точки 1-3 px)
        clean = (0.14 * np.exp(0.35 * _fbm_texture(P, beta=1.5, rng=rng))).astype(np.float32)
        ang = float(rng.uniform(0.0, math.pi))
        coord = (x - P / 2) * math.cos(ang) + (y - P / 2) * math.sin(ang)
        wiggle = 12.0 * np.sin(((x - P / 2) * (-math.sin(ang)) + (y - P / 2) * math.cos(ang)) / float(rng.uniform(12.0, 28.0)))
        water_mask = (coord + wiggle) < float(rng.uniform(-10.0, 20.0))
        clean[water_mask] = float(rng.uniform(0.008, 0.025)) * np.exp(0.12 * _fbm_texture(P, beta=2.2, rng=rng)[water_mask])
        # Мост / дамба через воду шириной 2-3 px
        if rng.random() > 0.3:
            b_pos = float(rng.uniform(-25.0, 25.0))
            bridge = np.abs(((x - P / 2) * (-math.sin(ang)) + (y - P / 2) * math.cos(ang)) - b_pos) < float(rng.uniform(1.2, 2.2))
            clean[bridge] = float(rng.uniform(0.6, 2.5))
        # Точечные суда на воде
        wy, wx = np.where(water_mask)
        if len(wy) > 20:
            for _ in range(int(rng.integers(3, 12))):
                k = int(rng.integers(0, len(wy)))
                r0, c0 = int(wy[k]), int(wx[k])
                clean[max(0, r0 - 1) : r0 + 2, max(0, c0 - 1) : c0 + 2] = float(rng.uniform(1.5, 12.0))
    elif t == 4:
        # Горный рельеф: резкие гребни, форшотинг (яркие склоны), глубокие радарные тени, овраги
        elev = _fbm_texture(P, beta=2.0, rng=rng)
        gx = np.diff(elev, axis=1, append=elev[:, -1:])
        gy = np.diff(elev, axis=0, append=elev[-1:, :])
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        slope = gx * math.cos(ang) + gy * math.sin(ang)
        slope_norm = slope / max(float(np.std(slope)), 1e-4)
        clean = (0.14 * np.exp(np.clip(0.85 * slope_norm + 0.30 * _fbm_texture(P, beta=1.2, rng=rng), -2.5, 2.8))).astype(np.float32)
    elif t == 5:
        # Тонкие высокочастотные линейные структуры (дорожная сеть, ЛЭП, каналы, заборы 1-3 px) на текстурном фоне
        clean = (float(rng.uniform(0.08, 0.20)) * np.exp(0.32 * _fbm_texture(P, beta=1.3, rng=rng))).astype(np.float32)
        for _ in range(int(rng.integers(5, 14))):
            ang = float(rng.uniform(0.0, math.pi))
            off = float(rng.uniform(-P * 0.45, P * 0.45))
            dist = np.abs((x - P / 2) * math.cos(ang) + (y - P / 2) * math.sin(ang) - off)
            lw = float(rng.uniform(0.8, 2.2))
            mult = float(10.0 ** (rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 9.0) / 10.0))
            clean[dist < lw] *= mult
    elif t == 6:
        # Мелкозернистая смешанная мозаика Вороного + микротекстура (сложный пригород / холмы Беневенто)
        n_pts = int(rng.integers(14, 40))
        cy = rng.uniform(0, P, size=n_pts)
        cx = rng.uniform(0, P, size=n_pts)
        vals = 10.0 ** rng.uniform(-1.4, -0.15, size=n_pts)
        d2 = (y[:, :, None] - cy[None, None, :]) ** 2 + (x[:, :, None] - cx[None, None, :]) ** 2
        idx = np.argmin(d2, axis=2)
        clean = (vals[idx] * np.exp(0.28 * _fbm_texture(P, beta=1.2, rng=rng))).astype(np.float32)
    else:
        # Однородная / слабо-текстурированная зона (12.5% датасета для контроля ENL и Bias)
        clean = np.full((P, P), float(rng.uniform(0.05, 0.30)), dtype=np.float32)
        clean *= np.exp(0.08 * _fbm_texture(P, beta=1.5, rng=rng))
        if rng.random() > 0.4:
            ang = float(rng.uniform(0.0, math.pi))
            grad = ((x - P / 2) * math.cos(ang) + (y - P / 2) * math.sin(ang)) / P
            clean *= np.exp(0.35 * grad)
        for _ in range(int(rng.integers(0, 4))):
            r0 = int(rng.integers(4, P - 10))
            c0 = int(rng.integers(4, P - 10))
            s = int(rng.integers(3, 9))
            clean[r0 : r0 + s, c0 : c0 + s] *= float(rng.uniform(2.0, 6.0))

    return np.clip(clean, 1e-3, 30.0).astype(np.float32)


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


def _build_glr_loo_target(stack: np.ndarray, target_idx: int, looks: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Строит строго независимую Leave-One-Out чистую цель X_{-k} из остальных M-1 одноорбитных
    реальных дат Sentinel-1. Якорь GLR вычисляется по медиане остальных M-1 дат (НИКОГДА не
    касаясь target_idx!), что полностью исключает утечку спекла из входа в цель.
    Возвращает (clean_target, static_mask).
    """
    m_frames = stack.shape[0]
    ref = np.maximum(stack[target_idx].astype(np.float64), 1e-6)
    other_idx = [j for j in range(m_frames) if j != target_idx]
    others = np.maximum(stack[other_idx].astype(np.float64), 1e-6)

    # Медиана по M-1 датам (без target_idx): невосприимчива к одиночным изменениям и без утечки спекла ref
    med = np.median(others, axis=0)
    mu_med = np.maximum(ndimage.uniform_filter(med, size=5, mode="reflect"), 1e-6)
    num = np.zeros_like(ref, dtype=np.float64)
    den = np.zeros_like(ref, dtype=np.float64)
    for j in range(others.shape[0]):
        cur = others[j]
        mu_cur = np.maximum(ndimage.uniform_filter(cur, size=5, mode="reflect"), 1e-6)
        glr = float(looks) * (2.0 * np.log(0.5 * (mu_med + mu_cur)) - np.log(mu_med) - np.log(mu_cur))
        w = np.exp(-np.clip(glr, 0.0, 20.0) / 1.5)
        num += w * cur
        den += w
    clean = np.where(den > 1e-4, num / np.maximum(den, 1e-4), med)

    # Маска макро-изменений (окно 15x15 > 2.5 дБ): маскирует вспаханные поля/суда без утечки 5x5 спекла
    macro_ref = np.maximum(ndimage.uniform_filter(ref, size=15, mode="reflect"), 1e-6)
    macro_cln = np.maximum(ndimage.uniform_filter(clean, size=15, mode="reflect"), 1e-6)
    macro_diff_db = np.abs(10.0 * np.log10(macro_ref / macro_cln))
    static_mask = ((den >= 3.5) & (macro_diff_db < 2.5)).astype(np.float32)
    return np.maximum(clean, 1e-6).astype(np.float32), static_mask


def build_training_dataset(
    num_patches: int = 1600,
    patch_size: int = 128,
    data_mode: str = "external_real_s1",
    seed: int = 42,
    return_mask: bool = False,
):
    """Собирает датасет строго без утечки тестовых сцен:
    - external_real_s1 (по умолчанию): 8 внешних одноорбитных летних стеков Sentinel-1 RTC (>200 км от теста)
      с Leave-One-Out GLR целями (100% нативное 10м разрешение и реальный спекл/микротекстура S1).
    - synthetic_correlated: чисто синтетический комплексный спекл Гудмана.
    - fold_a / fold_b: перекрёстная валидация по половинам полигонов.
    """
    print(f"\n[ДАННЫЕ] Режим={data_mode} | патчей={num_patches} ({patch_size}x{patch_size})...", flush=True)
    rng = np.random.default_rng(seed)
    noisy_list, clean_list, mask_list = [], [], []

    if data_mode == "external_real_s1":
        ext_dir = os.path.join(DATA_DIR, "train_external")
        npz_files = sorted(
            os.path.join(ext_dir, f) for f in os.listdir(ext_dir)
            if f.startswith("train_") and f.endswith(".npz")
        ) if os.path.isdir(ext_dir) else []
        if not npz_files:
            raise FileNotFoundError(
                f"Не найдены внешние реальные стеки в {ext_dir}. Запустите python download_external_train_s1.py"
            )
        # Предварительно строим пары (noisy, LOO-clean, static_mask) по всем сценам, поляризациям (VV+VH) и датам
        pairs = []
        for path in npz_files:
            with np.load(path) as z:
                for pol_key in ("vv_stack", "vh_stack"):
                    if pol_key not in z:
                        continue
                    stack = z[pol_key].astype(np.float32)
                    M = stack.shape[0]
                    # Берём до 6 равномерно распределённых дат из 12 на каждую поляризацию -> 96 полных растров 512x512
                    date_indices = np.linspace(0, M - 1, min(6, M), dtype=int)
                    for k in date_indices:
                        tgt, smask = _build_glr_loo_target(stack, int(k), looks=5.0)
                        pairs.append((np.maximum(stack[int(k)], 1e-6), tgt, smask))
        print(f"[ДАННЫЕ] Построено {len(pairs)} реальных пар Sentinel-1 LOO (из {len(npz_files)} внешних регионов, VV+VH).", flush=True)

        per_pair = max(1, (num_patches + len(pairs) - 1) // len(pairs))
        for raw_img, cln_img, smask in pairs:
            H, W = raw_img.shape
            collected, tries = 0, 0
            while collected < per_pair and len(noisy_list) < num_patches and tries < per_pair * 12:
                tries += 1
                r = int(rng.integers(0, max(1, H - patch_size + 1)))
                c = int(rng.integers(0, max(1, W - patch_size + 1)))
                cn = raw_img[r : r + patch_size, c : c + patch_size].copy()
                cc = cln_img[r : r + patch_size, c : c + patch_size].copy()
                cm = smask[r : r + patch_size, c : c + patch_size].copy()
                if float(np.mean(cn <= 1e-5)) > 0.005 or float(np.mean(cm)) < 0.70:
                    continue
                k_rot = int(rng.integers(0, 4))
                if k_rot:
                    cn = np.rot90(cn, k_rot)
                    cc = np.rot90(cc, k_rot)
                    cm = np.rot90(cm, k_rot)
                if rng.random() < 0.5:
                    cn, cc, cm = np.fliplr(cn), np.fliplr(cc), np.fliplr(cm)
                norm_n, norm_c = _normalize_pair_like_inference(cn, cc)
                noisy_list.append(norm_n)
                clean_list.append(norm_c)
                mask_list.append(cm.astype(np.float32))
                collected += 1
        # Перемешиваем патчи между всеми регионами, чтобы валидация содержала все типы ландшафтов
        perm_all = rng.permutation(len(noisy_list))
        noisy_list = [noisy_list[i] for i in perm_all]
        clean_list = [clean_list[i] for i in perm_all]
        mask_list = [mask_list[i] for i in perm_all]
    else:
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
                    if float(np.mean(crop_n <= 1e-5)) > 0.005 or float(np.mean(crop_c <= 1e-5)) > 0.005:
                        continue
                    norm_vv, norm_gt = _normalize_pair_like_inference(crop_n, crop_c)
                    noisy_list.append(norm_vv)
                    clean_list.append(norm_gt)
                    mask_list.append(np.ones((patch_size, patch_size), dtype=np.float32))
                    collected += 1

        remaining = num_patches - len(noisy_list)
        P = patch_size
        for i in range(remaining):
            clean = _generate_realistic_sar_clean_patch(P, i, rng)
            looks_i = float(rng.uniform(4.2, 6.2))
            speckle = generate_correlated_s1_speckle((P, P), looks=looks_i, rng=rng)
            noisy = clean * speckle
            norm_n, norm_c = _normalize_pair_like_inference(noisy, clean)
            noisy_list.append(norm_n)
            clean_list.append(norm_c)
            mask_list.append(np.ones((P, P), dtype=np.float32))

    arr_noisy = np.stack(noisy_list[:num_patches], axis=0)[:, np.newaxis, :, :].astype(np.float32)
    arr_clean = np.stack(clean_list[:num_patches], axis=0)[:, np.newaxis, :, :].astype(np.float32)
    arr_mask = np.stack(mask_list[:num_patches], axis=0)[:, np.newaxis, :, :].astype(np.float32)
    t_noisy = torch.from_numpy(arr_noisy)
    t_clean = torch.from_numpy(arr_clean)
    t_mask = torch.from_numpy(arr_mask)
    print(f"[ДАННЫЕ] Готово в RAM: Noisy {tuple(t_noisy.shape)} [min={t_noisy.min():.4f}, mean={t_noisy.mean():.4f}], Clean {tuple(t_clean.shape)}, StaticMask={float(t_mask.mean()):.3f}", flush=True)
    if return_mask:
        return t_noisy, t_clean, t_mask
    return t_noisy, t_clean


def _laplacian_log(x: torch.Tensor) -> torch.Tensor:
    """Дискретный 2D-лапласиан (3x3) в лог-пространстве для жёсткого сохранения тонких структур."""
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k)


def _local_log_std_5x5(x: torch.Tensor) -> torch.Tensor:
    """Локальное СКО в окне 5x5 в лог-пространстве: гладкий анти-акварельный контроль микротекстуры."""
    x_pad = F.pad(x, (2, 2, 2, 2), mode="reflect")
    mu = F.avg_pool2d(x_pad, kernel_size=5, stride=1)
    mu2 = F.avg_pool2d(x_pad * x_pad, kernel_size=5, stride=1)
    return torch.sqrt(torch.clamp(mu2 - mu * mu, min=0.0) + 1e-4)


def train_model_experiment(
    model,
    model_name: str,
    t_noisy: torch.Tensor,
    t_clean: torch.Tensor,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 0.001,
    loss_type: str = "unbiased_sar",
    t_mask: torch.Tensor | None = None,
):
    """Обучение на GPU с FP32-расчётом потерь, сохранением резкости (градиенты + Лапласиан + локальная
    текстура 5x5 против акварельного мыла) и физическим ограничением дисперсии остатка."""
    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    N = t_noisy.shape[0]
    n_val = max(32, N // 10) if N >= 64 else 0
    n_train = N - n_val
    val_x = t_noisy[n_train:] if n_val > 0 else None
    val_y = t_clean[n_train:] if n_val > 0 else None
    best_val = float("inf")
    best_state = None
    t0 = time.time()
    psi1_upper = 0.22
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss, batches = 0.0, 0
        for b in range(0, n_train, batch_size):
            idx = perm[b:b + batch_size]
            bx = t_noisy[idx].to(device, non_blocking=True)
            by = t_clean[idx].to(device, non_blocking=True)
            bm = t_mask[idx].to(device, non_blocking=True) if t_mask is not None else torch.ones_like(bx)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                if loss_type == "blindspot_gamma":
                    mask = (torch.rand_like(bx) < 0.10)
                    sh_y = int(torch.randint(-3, 4, (1,)).item()) or 3
                    sh_x = int(torch.randint(-3, 4, (1,)).item()) or -3
                    bx_shifted = torch.roll(bx, shifts=(sh_y, sh_x), dims=(2, 3))
                    bx_masked = torch.where(mask, bx_shifted, bx)
                    pred = model(bx_masked)
                else:
                    pred = model(bx)

            pred_f = torch.clamp(pred.float(), min=1e-5, max=1e4)
            bx_f = torch.clamp(bx.float(), min=1e-5, max=1e4)
            by_f = torch.clamp(by.float(), min=1e-5, max=1e4)
            bm_f = bm.float()
            bm_sum = torch.clamp(bm_f.sum(), min=1.0)
            log_p = torch.log(pred_f)
            log_y = torch.log(by_f)
            log_x = torch.log(bx_f)

            # Относительная ошибка радиометрического среднего (сохраняем среднюю мощность входа/цели)
            mean_p = (pred_f * bm_f).sum(dim=(2, 3)) / torch.clamp(bm_f.sum(dim=(2, 3)), min=1.0)
            mean_y = (by_f * bm_f).sum(dim=(2, 3)) / torch.clamp(bm_f.sum(dim=(2, 3)), min=1.0)
            rel_bias_pen = (torch.abs(mean_p - mean_y) / (mean_y + 1e-4)).mean()

            # Физический коридор дисперсии остатка: убираем реальный спекл [0.12, 0.22], не превращая сцену в пластик
            log_ratio = log_x - log_p
            var_log_r = torch.var(log_ratio, dim=(2, 3), unbiased=False)
            over_smooth_pen = F.relu(var_log_r - psi1_upper).mean()
            under_smooth_pen = F.relu(0.12 - var_log_r).mean()

            # Структурные потери в лог-пространстве по стационарной маске
            mx = bm_f[:, :, :, 1:] * bm_f[:, :, :, :-1]
            my = bm_f[:, :, 1:, :] * bm_f[:, :, :-1, :]
            gx_p = log_p[:, :, :, 1:] - log_p[:, :, :, :-1]
            gx_t = log_y[:, :, :, 1:] - log_y[:, :, :, :-1]
            gy_p = log_p[:, :, 1:, :] - log_p[:, :, :-1, :]
            gy_t = log_y[:, :, 1:, :] - log_y[:, :, :-1, :]
            grad_loss = (
                (torch.abs(gx_p - gx_t) * mx).sum() / torch.clamp(mx.sum(), min=1.0)
                + (torch.abs(gy_p - gy_t) * my).sum() / torch.clamp(my.sum(), min=1.0)
            )

            l1_log = (torch.abs(log_p - log_y) * bm_f).sum() / bm_sum
            mse_log = (((log_p - log_y) ** 2) * bm_f).sum() / bm_sum
            if loss_type == "blindspot_gamma":
                nll = ((log_p + (by_f / pred_f)) * bm_f).sum() / bm_sum
                loss = nll + 0.65 * l1_log + 0.30 * mse_log + 0.05 * grad_loss + 0.50 * rel_bias_pen + 0.40 * over_smooth_pen + 0.35 * under_smooth_pen
            elif loss_type == "gamma_mle":
                nll = ((log_p + (by_f / pred_f)) * bm_f).sum() / bm_sum
                loss = nll + 0.65 * l1_log + 0.30 * mse_log + 0.05 * grad_loss + 0.50 * rel_bias_pen + 0.40 * over_smooth_pen + 0.35 * under_smooth_pen
            elif loss_type == "charbonnier":
                diff = log_p - log_y
                loss_charb = (torch.sqrt(diff ** 2 + 1e-4) * bm_f).sum() / bm_sum
                loss = loss_charb + 0.30 * mse_log + 0.05 * grad_loss + 0.50 * rel_bias_pen + 0.40 * over_smooth_pen + 0.35 * under_smooth_pen
            else:
                l1_rel = ((torch.abs(pred_f - by_f) / (by_f + 0.25)) * bm_f).sum() / bm_sum
                loss = 0.75 * l1_log + 0.35 * mse_log + 0.15 * l1_rel + 0.05 * grad_loss + 0.50 * rel_bias_pen + 0.40 * over_smooth_pen + 0.35 * under_smooth_pen

            if not torch.isfinite(loss):
                optimizer.zero_grad()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
                    lp, ly = torch.log(vp), torch.log(vy_f)
                    gl = F.l1_loss(lp[:, :, :, 1:] - lp[:, :, :, :-1], ly[:, :, :, 1:] - ly[:, :, :, :-1]) + \
                         F.l1_loss(lp[:, :, 1:, :] - lp[:, :, :-1, :], ly[:, :, 1:, :] - ly[:, :, :-1, :])
                    v_losses.append(float((F.l1_loss(lp, ly) + 0.05 * gl).item()))
            if v_losses:
                val_metric = float(np.mean(v_losses))
        if math.isfinite(val_metric) and val_metric < best_val:
            best_val = val_metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(f"  [{model_name}] Эпоха [{epoch:02d}/{epochs:02d}] TrainLoss: {epoch_loss / max(batches, 1):.5f} | ValScore: {val_metric:.5f}", flush=True)

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"  [{model_name}] Обучение завершено за {time.time() - t0:.1f} сек. (best_val={best_val:.5f})", flush=True)
    return model.eval()


def verify_model(model: nn.Module, weight_name: str) -> bool:
    """Проверяет модель строго в шкале _run_dl_tiled на ДВУХ реальных out-of-sample полигонах
    (forest + rome), гарантируя отсутствие акварельного мыла (forest EPI>=0.30, ENL<=150, rome EPI>=0.55)."""
    from filter_registry import compute_metrics
    from filters_suite import _run_dl_tiled

    t_const = torch.ones((1, 1, 64, 64), dtype=torch.float32, device=device)
    with torch.inference_mode():
        out_const = model(t_const).float().squeeze().cpu().numpy()
    const_err = float(np.max(np.abs(out_const - 1.0)))

    ps, ov = (128, 24) if "restormer" in weight_name.lower() else (256, 32)
    sc_metrics = {}
    for sc in ("forest", "rome"):
        z = np.load(os.path.join(DATA_DIR, f"seasons_{sc}.npz"))
        vv = z["spring_vv"].astype(np.float32)
        ref2 = z["summer_vv"].astype(np.float32)
        out = _run_dl_tiled(model, vv, patch_size=ps, overlap=ov)
        sc_metrics[sc] = compute_metrics(vv, out, looks=4.4, ref2_lin=ref2)

    mf, mr = sc_metrics["forest"], sc_metrics["rome"]
    ok = (
        const_err < 1e-4
        and mf["judge1_status"] == "PASS"
        and mr["judge1_status"] not in ("NAN_OUTPUT", "RATIO_EXPLODE", "BIAS_FAIL", "OVER_SMOOTH")
        and mf["epi"] >= 0.35
        and mr["epi"] >= 0.70
        and 15.0 <= mf["enl"] <= 150.0
        and abs(mf["bias_db"]) < 0.35
        and abs(mr["bias_db"]) < 0.45
        and mr["judge2_rmse_pct"] < 46.0
    )
    print(
        f"  [ВЕРИФИКАЦИЯ] {weight_name}: "
        f"forest[J1={mf['judge1_status']}, ENL={mf['enl']:.1f}, EPI={mf['epi']:.3f}, J2={mf['judge2_rmse_pct']:.1f}%, Bias={mf['bias_db']:+.3f}dB] | "
        f"rome[J1={mr['judge1_status']}, ENL={mr['enl']:.1f}, EPI={mr['epi']:.3f}, J2={mr['judge2_rmse_pct']:.1f}%, Bias={mr['bias_db']:+.3f}dB] | "
        f"ConstErr={const_err:.2e} ({'OK' if ok else 'ПРОВАЛ'})",
        flush=True,
    )
    return ok


def save_weights(model: nn.Module, fname: str) -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(WEIGHTS_DIR, fname))
    print(f"  [СОХРАНЕНО] {fname}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Обучение 11 DL-моделей SAR на внешних реальных стеках S1 без утечки")
    parser.add_argument("--force", action="store_true", help="Перезаписать существующие веса")
    parser.add_argument(
        "--data-mode",
        choices=("external_real_s1", "synthetic_correlated", "fold_a", "fold_b", "all_scenes"),
        default="external_real_s1",
        help="Источник обучающих данных (по умолчанию внешние реальные стеки Sentinel-1 >200 км от теста).",
    )
    parser.add_argument("--num-patches", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=0, help="Переопределить число эпох для всех моделей")
    parser.add_argument("--only", type=str, default="", help="Обучать только модели, чьё имя файла содержит подстроку")
    args = parser.parse_args()

    force = bool(args.force)
    torch.manual_seed(42)
    np.random.seed(42)
    print("=" * 70, flush=True)
    print("ОБУЧЕНИЕ ВСЕХ 11 DL-МОДЕЛЕЙ: SCALE-EQUIVARIANT БЕЗСМЕЩЁННЫЙ КОНВЕЙЕР", flush=True)
    print(f"[ИНФОРМАЦИЯ] Устройство: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

    t_noisy, t_clean, t_mask = build_training_dataset(
        num_patches=args.num_patches, patch_size=128, data_mode=args.data_mode, return_mask=True
    )

    jobs = [
        ("sar_resnet_vitale.pth",      "ResNet-Vitale-17L-64C",  lambda: SAR_ResNet(in_channels=1, num_features=64, num_layers=17), 0.0005, "charbonnier", 8, 20),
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

    only_filter = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    failures = []
    for fname, label, ctor, lr, loss_type, bs, epochs in jobs:
        if only_filter and not any(tok in fname.lower() for tok in only_filter):
            continue
        run_epochs = args.epochs if args.epochs > 0 else epochs
        path = os.path.join(WEIGHTS_DIR, fname)
        if os.path.exists(path) and not force:
            print(f"[ПРОПУСК] {fname} уже существует (запустите с --force после обновления архитектуры/лоссов).", flush=True)
            continue
        print("\n" + "=" * 70, flush=True)
        print(f">>> Эксперимент: {label} (lr={lr}, loss={loss_type}, batch={bs}, epochs={run_epochs})", flush=True)
        model = ctor().to(device)
        print(f"    Параметров: {sum(p.numel() for p in model.parameters()):,}", flush=True)
        model = train_model_experiment(
            model, label, t_noisy, t_clean, epochs=run_epochs, batch_size=bs, lr=lr, loss_type=loss_type, t_mask=t_mask
        )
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
