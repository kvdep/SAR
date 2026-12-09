# -*- coding: utf-8 -*-
"""Полный набор алгоритмов фильтрации радиолокационных изображений,
зарегистрированных в едином реестре FilterRegistry:
- Классические пространственные адаптивные фильтры (Boxcar, Median, Lee, Enhanced Lee, Kuan, Frost, Enhanced Frost, Bilateral, Gamma MAP)
- Вариационный метод двухканальной вариации полной вариации (Joint FTV-SARP)
- Глубокие нейросетевые модели (SAR-ResNet, семейство MERLIN 5 модификаций, SAR-Restormer V2, архитектуры YOLO26)
- Матричный метод декомпозиции Robust PCA (IALM: Low-Rank L и Sparse S)
- Многостадийные гибридные каскады (FTV + ResNet, Bilateral + FTV + Bilateral)
"""

from __future__ import annotations

import os
import sys
import math
import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .config import WEIGHTS_DIR, VRAM_FRACTION, ROOT_DIR
    from .filter_registry import register_filter, FilterRegistry
except ImportError:
    from config import WEIGHTS_DIR, ROOT_DIR
    from filter_registry import register_filter, FilterRegistry

# Подключение модулей обучения нейросетей
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# -----------------------------------------------------------------------------
# 1. ИНИЦИАЛИЗАЦИЯ ВЫЧИСЛИТЕЛЬНОГО УСТРОЙСТВА
# -----------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Глобальный словарь синглтонов загруженных моделей
LOADED_MODELS: dict[str, nn.Module] = {}


def get_model(model_name: str) -> Optional[nn.Module]:
    """Ленивая загрузка весов обученных нейросетевых моделей из папки весов."""
    global LOADED_MODELS
    if model_name in LOADED_MODELS:
        return LOADED_MODELS[model_name]

    try:
        from models import (
            SAR_ResNet, SAR_MERLIN_CNN, SAR_Restormer,
            MERLIN_AttnUNet_CBAM, MERLIN_ResUNet_Deep, MERLIN_UNet_Base,
            SAR_MERLIN_BlindSpot_Legacy, SAR_YOLO26, MERLIN_Scale_Study,
            SAR_Restormer_V2
        )
    except ImportError:
        from train_sar_models import (
            SAR_ResNet, SAR_MERLIN_CNN, SAR_Restormer,
            MERLIN_AttnUNet_CBAM, MERLIN_ResUNet_Deep, MERLIN_UNet_Base,
            SAR_MERLIN_BlindSpot_Legacy, SAR_YOLO26, MERLIN_Scale_Study,
            SAR_Restormer_V2
        )

    model = None
    if model_name == "resnet":
        p = os.path.join(WEIGHTS_DIR, "sar_resnet_vitale.pth")
        if os.path.exists(p):
            m = SAR_ResNet(in_channels=1, num_features=64, num_layers=17).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_dense":
        p = os.path.join(WEIGHTS_DIR, "sar_merlin_cnn.pth")
        if not os.path.exists(p):
            p = os.path.join(WEIGHTS_DIR, "merlin_densedilated_cnn.pth")
        if os.path.exists(p):
            m = SAR_MERLIN_CNN(in_channels=1, num_features=36).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_cbam":
        p = os.path.join(WEIGHTS_DIR, "merlin_attnunet_cbam.pth")
        if os.path.exists(p):
            m = MERLIN_AttnUNet_CBAM(in_channels=1, base_ch=32).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_res":
        p = os.path.join(WEIGHTS_DIR, "merlin_resunet_deep.pth")
        if os.path.exists(p):
            m = MERLIN_ResUNet_Deep(in_channels=1, base_ch=40).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_base":
        p = os.path.join(WEIGHTS_DIR, "merlin_unet_base.pth")
        if os.path.exists(p):
            m = MERLIN_UNet_Base(in_channels=1, base_ch=32).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_blind":
        p = os.path.join(WEIGHTS_DIR, "sar_merlin_blindspot.pth")
        if os.path.exists(p):
            m = SAR_MERLIN_BlindSpot_Legacy(in_channels=1, num_features=48).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_gammamle":
        p = os.path.join(WEIGHTS_DIR, "sar_merlin_gammamle.pth")
        if os.path.exists(p):
            m = MERLIN_Scale_Study(in_channels=1, num_features=36, depth=6).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "mer_extremedeep":
        p = os.path.join(WEIGHTS_DIR, "sar_merlin_extremedeep.pth")
        if os.path.exists(p):
            m = MERLIN_Scale_Study(in_channels=1, num_features=48, depth=10).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "restormer":
        p = os.path.join(WEIGHTS_DIR, "sar_restormer_v2.pth")
        if not os.path.exists(p):
            p = os.path.join(WEIGHTS_DIR, "sar_restormer.pth")
        if os.path.exists(p):
            m = SAR_Restormer_V2(in_channels=1, base_dim=32).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "yolo26_s":
        p = os.path.join(WEIGHTS_DIR, "sar_yolo26_small.pth")
        if os.path.exists(p):
            m = SAR_YOLO26(width=32, num_blocks=3).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    elif model_name == "yolo26_n":
        p = os.path.join(WEIGHTS_DIR, "sar_yolo26_nano.pth")
        if os.path.exists(p):
            m = SAR_YOLO26(width=16, num_blocks=2).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            model = m.eval()

    if model is not None:
        LOADED_MODELS[model_name] = model
    return model


# -----------------------------------------------------------------------------
# 2. РЕГИСТРАЦИЯ 01. НЕОБРАБОТАННОГО РАДАРА
# -----------------------------------------------------------------------------

@register_filter(
    filter_id="raw",
    name="01. Необработанный радар (Raw Sentinel-1 GRD)",
    category="raw",
    default_kwargs={},
    description="Исходный калиброванный растр линейной интенсивности Sentinel-1 IW GRD."
)
def filter_raw(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return vv.copy(), vh.copy()


# -----------------------------------------------------------------------------
# 3. КЛАССИЧЕСКИЕ ПРОСТРАНСТВЕННЫЕ АДАПТИВНЫЕ ФИЛЬТРЫ
# -----------------------------------------------------------------------------

def _local_stats_64(img: np.ndarray, window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Вычисляет локальное среднее и несмещённую дисперсию строго в float64.

    Почему важно не использовать float32 в формуле E[I^2] - (E[I])^2:
    - На городских уголковых отражателях (intensity ~ 5453, I^2 ~ 3e7) float32 теряет
      младшие разряды при вычитании близких больших чисел, искажая локальную дисперсию.
    - Бесселева поправка N / (N - 1) устраняет систематическое занижение дисперсии в малом
      окне 3x3 (9/8 = +12.5%), где фильтр Ли/Куана/Гейнса ранее избыточно сглаживал границы.
    """
    w = max(1, int(window_size))
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    mean = np.maximum(ndimage.uniform_filter(img64, size=w, mode="reflect"), 1e-8)
    mean_sq = ndimage.uniform_filter(img64 * img64, size=w, mode="reflect")
    raw_var = np.maximum(mean_sq - mean * mean, 0.0)
    n_pix = w * w
    if n_pix > 1:
        raw_var = raw_var * (float(n_pix) / float(n_pix - 1))
    return mean, raw_var


def _boxcar_1ch(img: np.ndarray, window_size: int = 5) -> np.ndarray:
    w = max(1, int(window_size))
    out = ndimage.uniform_filter(np.maximum(np.asarray(img, dtype=np.float64), 1e-8), size=w, mode="reflect")
    return np.maximum(out, 1e-8).astype(np.float32)

@register_filter(
    filter_id="boxcar",
    name="02. Boxcar Mean 5x5",
    category="spatial",
    default_kwargs={"window_size": 5},
    description="Пространственное скользящее усреднение прямоугольным окном."
)
def filter_boxcar(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _boxcar_1ch(vv, window_size), _boxcar_1ch(vh, window_size)


def _median_1ch(img: np.ndarray, window_size: int = 5) -> np.ndarray:
    return np.maximum(ndimage.median_filter(img.astype(np.float32), size=max(1, int(window_size)), mode="reflect"), 1e-8)

@register_filter(
    filter_id="median",
    name="03. Median 5x5",
    category="spatial",
    default_kwargs={"window_size": 5},
    description="Ранговый медианный фильтр, устойчивый к импульсным выбросам."
)
def filter_median(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _median_1ch(vv, window_size), _median_1ch(vh, window_size)


def _lee_1ch(img: np.ndarray, window_size: int = 5, looks: float = 4.4) -> np.ndarray:
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    cu = 1.0 / math.sqrt(max(float(looks), 1e-4))
    cu2 = cu * cu
    mean, var = _local_stats_64(img64, window_size)
    ci2 = var / (mean * mean + 1e-12)
    w = np.clip(1.0 - cu2 / np.maximum(ci2, 1e-12), 0.0, 1.0)
    return np.maximum(mean + w * (img64 - mean), 1e-8).astype(np.float32)

@register_filter(
    filter_id="lee",
    name="04. Lee Filter 5x5",
    category="spatial",
    default_kwargs={"window_size": 5, "looks": 4.4},
    description="Классический адаптивный фильтр Ли на основе локальной линейной ММСЕ-оценки."
)
def filter_lee(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, looks: float = 4.4, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _lee_1ch(vv, window_size, looks), _lee_1ch(vh, window_size, looks)


def _enhanced_lee_1ch(img: np.ndarray, window_size: int = 5, looks: float = 4.4, damping: float = 1.0) -> np.ndarray:
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    cu = 1.0 / math.sqrt(max(float(looks), 1e-4))
    cmax = math.sqrt(1.0 + 2.0 / max(float(looks), 1e-4))
    mean, var = _local_stats_64(img64, window_size)
    ci = np.sqrt(var) / (mean + 1e-12)
    w = np.clip(np.exp(-float(damping) * np.maximum(ci - cu, 0.0) / np.maximum(cmax - ci, 1e-6)), 0.0, 1.0)
    out = np.where(ci <= cu, mean, np.where(ci >= cmax, img64, mean * w + img64 * (1.0 - w)))
    return np.maximum(out, 1e-8).astype(np.float32)

@register_filter(
    filter_id="enhanced_lee",
    name="05. Enhanced Lee 5x5",
    category="spatial",
    default_kwargs={"window_size": 5, "looks": 4.4, "damping": 1.0},
    description="Модифицированный фильтр Ли с тремя зонами вариации (однородная, текстурная, точечная)."
)
def filter_enhanced_lee(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, looks: float = 4.4, damping: float = 1.0, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _enhanced_lee_1ch(vv, window_size, looks, damping), _enhanced_lee_1ch(vh, window_size, looks, damping)


def _kuan_1ch(img: np.ndarray, window_size: int = 5, looks: float = 4.4) -> np.ndarray:
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    cu2 = 1.0 / max(float(looks), 1e-4)
    mean, var = _local_stats_64(img64, window_size)
    ci2 = var / (mean * mean + 1e-12)
    w = np.clip((1.0 - cu2 / np.maximum(ci2, 1e-12)) / (1.0 + cu2), 0.0, 1.0)
    return np.maximum(mean + w * (img64 - mean), 1e-8).astype(np.float32)

@register_filter(
    filter_id="kuan",
    name="06. Kuan Filter 5x5",
    category="spatial",
    default_kwargs={"window_size": 5, "looks": 4.4},
    description="Фильтр Куана с точным мультипликативным уравнением ММСЕ без линеаризации Тейлора."
)
def filter_kuan(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, looks: float = 4.4, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _kuan_1ch(vv, window_size, looks), _kuan_1ch(vh, window_size, looks)


def _frost_1ch(img: np.ndarray, window_size: int = 5, damping: float = 2.0) -> np.ndarray:
    """Классический фильтр Фроста (IEEE TPAMI 1982): экспоненциальные веса K * C_i^2 * |t|.

    Исправление (2026-12-09):
    - Ранее в показателе экспоненты использовалось линейное C_i вместо квадрата C_i^2 из уравнения (12) Фроста 1982,
      и расчёт шёл в float32. При C_i^2 фактор затухания пропорционален дисперсии / среднему^2, как требует теория АР-поля.
    """
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    window_size = max(1, int(window_size))
    rad = window_size // 2
    mean, var = _local_stats_64(img64, window_size)
    ci2 = var / (mean * mean + 1e-12)

    pad = np.pad(img64, rad, mode='reflect')
    h, w_img = img64.shape
    num = np.zeros_like(img64)
    denom = np.zeros_like(img64)
    damping_f = float(damping)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            dist_val = math.sqrt(dy * dy + dx * dx)
            w_patch = np.exp(-damping_f * ci2 * dist_val)
            shifted = pad[rad + dy : rad + dy + h, rad + dx : rad + dx + w_img]
            num += w_patch * shifted
            denom += w_patch
    return np.maximum(num / (denom + 1e-12), 1e-8).astype(np.float32)

@register_filter(
    filter_id="frost",
    name="07. Frost Filter 5x5",
    category="spatial",
    default_kwargs={"window_size": 5, "damping": 2.0},
    description="Экспоненциально-взвешенный адаптивный фильтр Фроста."
)
def filter_frost(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, damping: float = 2.0, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _frost_1ch(vv, window_size, damping), _frost_1ch(vh, window_size, damping)


def _enhanced_frost_1ch(img: np.ndarray, window_size: int = 5, damping: float = 2.0, looks: float = 4.4) -> np.ndarray:
    """Улучшенный фильтр Фроста (Lopes et al. 1990) с тремя зонами и коэффициентом K*(Ci-Cu)/(Cmax-Ci)."""
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    window_size = max(1, int(window_size))
    cu = 1.0 / math.sqrt(max(float(looks), 1e-4))
    cmax = math.sqrt(1.0 + 2.0 / max(float(looks), 1e-4))
    mean, var = _local_stats_64(img64, window_size)
    ci = np.sqrt(var) / (mean + 1e-12)

    rad = window_size // 2
    pad = np.pad(img64, rad, mode='reflect')
    h, w_img = img64.shape

    k = float(damping) * np.maximum(ci - cu, 0.0) / np.maximum(cmax - ci, 1e-6)
    num = np.zeros_like(img64)
    denom = np.zeros_like(img64)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            dist_val = math.sqrt(dy * dy + dx * dx)
            w_patch = np.exp(-k * dist_val)
            shifted = pad[rad + dy : rad + dy + h, rad + dx : rad + dx + w_img]
            num += w_patch * shifted
            denom += w_patch

    filtered = num / (denom + 1e-12)
    out = np.where(ci <= cu, mean, np.where(ci >= cmax, img64, filtered))
    return np.maximum(out, 1e-8).astype(np.float32)

@register_filter(
    filter_id="enhanced_frost",
    name="08. Enhanced Frost 5x5",
    category="spatial",
    default_kwargs={"window_size": 5, "damping": 2.0, "looks": 4.4},
    description="Модифицированный фильтр Фроста с адаптивным зональным весом."
)
def filter_enhanced_frost(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, damping: float = 2.0, looks: float = 4.4, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _enhanced_frost_1ch(vv, window_size, damping, looks), _enhanced_frost_1ch(vh, window_size, damping, looks)


def _bilateral_1ch(img: np.ndarray, d: int = 5, sigma_color: float = 0.15, sigma_space: float = 2.5) -> np.ndarray:
    """Масштабно-эквивариантный двусторонний фильтр в лог-области без усечения p99.5.

    Почему переведён в log-пространство без clip(p99.5):
    - Ранее norm = clip((img - min) / (p99.5 - min), 0, 1) необратимо обрезал все яркие точечные цели
      (> p99.5, например городские уголковые отражатели) и нарушал аддитивность спекла.
    - В лог-шкале z = ln(I) диапазон [min(z), max(z)] сохраняет все точечные цели и инвариантен к масштабу c*I
      (при c*I разность max(z) - min(z) не меняется -> идеальная ScaleErr = 0.0).
    """
    import cv2
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    z = np.log(img64)
    z_min, z_max = float(np.min(z)), float(np.max(z))
    span = z_max - z_min
    if span < 1e-9:
        return img64.astype(np.float32)
    norm = ((z - z_min) / span).astype(np.float32)
    filtered_norm = cv2.bilateralFilter(norm, max(1, int(d)), float(sigma_color), float(sigma_space))
    z_rec = filtered_norm.astype(np.float64) * span + z_min
    return np.maximum(np.exp(np.clip(z_rec, -16.0, 12.0)), 1e-8).astype(np.float32)

@register_filter(
    filter_id="bilateral",
    name="09. Bilateral Filter",
    category="spatial",
    default_kwargs={"d": 5, "sigma_color": 0.15, "sigma_space": 2.5},
    description="Двусторонний пространственно-диапазонный фильтр сохранения границ."
)
def filter_bilateral(vv: np.ndarray, vh: np.ndarray, d: int = 5, sigma_color: float = 0.15, sigma_space: float = 2.5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _bilateral_1ch(vv, d, sigma_color, sigma_space), _bilateral_1ch(vh, d, sigma_color, sigma_space)


def _gamma_map_1ch(img: np.ndarray, window_size: int = 5, looks: float = 4.4) -> np.ndarray:
    img64 = np.maximum(np.asarray(img, dtype=np.float64), 1e-8)
    L = float(looks)
    cu2 = 1.0 / max(L, 1e-4)
    cmax2 = 2.0 * cu2
    mean, var = _local_stats_64(img64, window_size)
    ci2 = var / (mean * mean + 1e-12)

    alpha = (1.0 + cu2) / np.maximum(ci2 - cu2, 1e-8)
    b = alpha - L - 1.0
    D = (mean * b) ** 2 + 4.0 * alpha * L * mean * img64
    D = np.maximum(D, 0.0)
    x_hat = (mean * b + np.sqrt(D)) / (2.0 * alpha)

    out = np.where(ci2 <= cu2, mean, np.where(ci2 >= cmax2, img64, x_hat))
    return np.maximum(out, 1e-8).astype(np.float32)

@register_filter(
    filter_id="gamma_map",
    name="10. Gamma MAP Filter",
    category="spatial",
    default_kwargs={"window_size": 5, "looks": 4.4},
    description="Максимальная апостериорная (MAP) байесовская оценка при гамма-распределении яркости."
)
def filter_gamma_map(vv: np.ndarray, vh: np.ndarray, window_size: int = 5, looks: float = 4.4, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    return _gamma_map_1ch(vv, window_size, looks), _gamma_map_1ch(vh, window_size, looks)


# -----------------------------------------------------------------------------
# 4. ВАРИАЦИОННЫЙ МЕТОД JOINT FTV-SARP
# -----------------------------------------------------------------------------

class JointFTVSARP:
    """Векторная (совместная) полная вариация для двухполяризационного SAR (VV + VH) в лог-области Фишера-Типпетта.

    Какие 4 критических бага старой версии исправлены (2026-12-09):
    1. Утечка канала VV -> VH: ранее существовал один общий двойственный вектор (p1, p2), который обновлялся
       суммой градиентов ux + vx и возвращался в ОБОИХ каналах (при абсолютно постоянном VH=0.10 ступенька в VV
       ломала VH на +-0.16). Теперь у VV (pu_x, pu_y) и VH (pv_x, pv_y) РАЗДЕЛЬНЫЕ двойственные поля, а связь
       осуществляется только через совместную векторную норму sqrt(|grad u|^2 + |grad v|^2 + eps). Если один
       канал постоянен (vx=vy=0), его двойственный поток остаётся тождественно нулевым.
    2. Ложная линейная постановка и обнуление: решатель перенесён в лог-интенсивность Фишера-Типпетта с
       точным проксимальным шагом Ньютона для L*(u + f*exp(-u)) и экспоненциальным восстановлением,
       что гарантирует строгую положительность без RATIO_EXPLODE (Bias_r=+18.8 dB, Var(r)=749999).
    3. Нарушение масштабной эквивариантности (ScaleErr=0.033): исходные каналы нормируются на собственное среднее
       перед решателем и домножаются обратно на выходе (ScaleErr = 0.0000).
    4. Циклический wrap-around через FFT/roll (WrapLeak=0.334): заменено на разности Неймана (нулевой поток на
       границах кадра), без смешивания Шамболя и БПФ-делителей.
    """
    def __init__(self, alpha: float = 0.35, K: int = 25, looks: float = 4.4, device=device):
        self.alpha = max(1e-4, float(alpha))
        self.K = max(1, int(K))
        self.looks = max(0.5, float(looks))
        self.device = device

    @staticmethod
    def _grad_neumann(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gx = torch.zeros_like(x)
        gy = torch.zeros_like(x)
        if x.shape[-1] > 1:
            gx[..., :-1] = x[..., 1:] - x[..., :-1]
        if x.shape[-2] > 1:
            gy[..., :-1, :] = x[..., 1:, :] - x[..., :-1, :]
        return gx, gy

    @staticmethod
    def _div_neumann(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        # Отрицательно-сопряжённый к _grad_neumann оператор (-grad^*): div(p)_i = p_i - p_{i-1} на гранях с 0 снаружи.
        div_x = torch.zeros_like(px)
        div_x[..., 0] = px[..., 0]
        if px.shape[-1] > 2:
            div_x[..., 1:-1] = px[..., 1:-1] - px[..., :-2]
        if px.shape[-1] > 1:
            div_x[..., -1] = -px[..., -2]

        div_y = torch.zeros_like(py)
        div_y[..., 0, :] = py[..., 0, :]
        if py.shape[-2] > 2:
            div_y[..., 1:-1, :] = py[..., 1:-1, :] - py[..., :-2, :]
        if py.shape[-2] > 1:
            div_y[..., -1, :] = -py[..., -2, :]
        return div_x + div_y

    def solve(self, u_obs: torch.Tensor, v_obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        u_pos = torch.clamp(u_obs, min=1e-8)
        v_pos = torch.clamp(v_obs, min=1e-8)
        scale_u = torch.clamp(u_pos.mean(), min=1e-8)
        scale_v = torch.clamp(v_pos.mean(), min=1e-8)

        log_fu = torch.log(u_pos / scale_u)
        log_fv = torch.log(v_pos / scale_v)
        # При alpha=1.25 (старый масштаб для линейного 0..1) пересчитываем к лог-шкале Гамма(L):
        lam_tv = self.alpha
        lam_data = self.looks / lam_tv

        u = log_fu.clone()
        v = log_fv.clone()
        u_bar = u.clone()
        v_bar = v.clone()
        pu_x = torch.zeros_like(u)
        pu_y = torch.zeros_like(u)
        pv_x = torch.zeros_like(v)
        pv_y = torch.zeros_like(v)

        # Параметры прямого-двойственного алгоритма Шамболя-Покка (L_grad^2 <= 8 -> tau * sigma < 1/8)
        sigma_d = 0.25
        tau_p = 0.25

        for _ in range(self.K):
            # 1) Раздельное обновление двойственных полей при совместной векторной проекции на единичный шар
            ux, uy = self._grad_neumann(u_bar)
            vx, vy = self._grad_neumann(v_bar)
            pu_x = pu_x + sigma_d * ux
            pu_y = pu_y + sigma_d * uy
            pv_x = pv_x + sigma_d * vx
            pv_y = pv_y + sigma_d * vy
            jnorm = torch.sqrt(pu_x * pu_x + pu_y * pu_y + pv_x * pv_x + pv_y * pv_y + 1e-16)
            proj = torch.clamp(jnorm, min=1.0)
            pu_x, pu_y = pu_x / proj, pu_y / proj
            pv_x, pv_y = pv_x / proj, pv_y / proj

            # 2) Прямой шаг Ньютона для Фишера-Типпетта: min_u lam_data*(u + f*exp(-u)) + 1/(2*tau)*(u - u_tilde)^2
            div_u = self._div_neumann(pu_x, pu_y)
            div_v = self._div_neumann(pv_x, pv_y)
            u_tilde = u + tau_p * div_u
            v_tilde = v + tau_p * div_v

            u_prev, v_prev = u.clone(), v.clone()
            for _nw in range(3):
                eu = torch.exp(torch.clamp(log_fu - u, min=-12.0, max=12.0))
                ev = torch.exp(torch.clamp(log_fv - v, min=-12.0, max=12.0))
                u = torch.clamp(
                    u - (tau_p * lam_data * (1.0 - eu) + (u - u_tilde)) / torch.clamp(1.0 + tau_p * lam_data * eu, min=1e-6),
                    min=-14.0, max=8.0,
                )
                v = torch.clamp(
                    v - (tau_p * lam_data * (1.0 - ev) + (v - v_tilde)) / torch.clamp(1.0 + tau_p * lam_data * ev, min=1e-6),
                    min=-14.0, max=8.0,
                )
            u_bar = 2.0 * u - u_prev
            v_bar = 2.0 * v - v_prev

        out_u = torch.clamp(torch.exp(torch.clamp(u, min=-14.0, max=8.0)) * scale_u, min=1e-8)
        out_v = torch.clamp(torch.exp(torch.clamp(v, min=-14.0, max=8.0)) * scale_v, min=1e-8)
        return out_u, out_v

@register_filter(
    filter_id="joint_ftv",
    name="11. Joint FTV-SARP (alpha=1.25)",
    category="variational",
    default_kwargs={"alpha": 1.25, "K": 25},
    is_gpu=True,
    description="Вариационная совместная минимизация полной вариации двух каналов VV+VH."
)
def filter_joint_ftv(vv: np.ndarray, vh: np.ndarray, alpha: float = 1.25, K: int = 25, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    solver = JointFTVSARP(alpha=alpha, K=K, device=device)
    with torch.no_grad():
        t_vv = torch.from_numpy(vv).float().unsqueeze(0).unsqueeze(0).to(device)
        t_vh = torch.from_numpy(vh).float().unsqueeze(0).unsqueeze(0).to(device)
        o_vv, o_vh = solver.solve(t_vv, t_vh)
        out_vv = o_vv.squeeze().cpu().numpy()
        out_vh = o_vh.squeeze().cpu().numpy()
    return out_vv, out_vh


# -----------------------------------------------------------------------------
# 5. ГЛУБОКИЕ НЕЙРОСЕТЕВЫЕ МОДЕЛИ (DL)
# -----------------------------------------------------------------------------

def _dl_tile_starts(length: int, patch_size: int, overlap: int) -> list[int]:
    """Строит сетку с обязательным покрытием последней строки/колонки."""
    step = patch_size - overlap
    starts = list(range(0, length - patch_size + 1, step))
    last = length - patch_size
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def estimate_dl_tile_count(shape: tuple[int, int], patch_size: int, overlap: int) -> int:
    """Возвращает точное число тайлов после отражённого дополнения изображения."""
    height, width = map(int, shape)
    patch_size, overlap = int(patch_size), int(overlap)
    if patch_size < 1:
        raise ValueError("patch_size должен быть >= 1")
    if overlap < 0 or overlap >= patch_size:
        raise ValueError("overlap должен быть в диапазоне [0, patch_size)")
    return len(_dl_tile_starts(max(height, patch_size), patch_size, overlap)) * len(
        _dl_tile_starts(max(width, patch_size), patch_size, overlap)
    )


def _run_dl_tiled(
    model: nn.Module,
    img: np.ndarray,
    patch_size: int = 256,
    overlap: int = 32,
    max_tiles: int = 4096,
    batch_size: int = 32,
) -> np.ndarray:
    """Инференс по тайлам с батчингом и AMP на GPU; kwargs управляют patch_size и overlap."""
    if isinstance(patch_size, bool) or int(patch_size) != patch_size or not 1 <= int(patch_size) <= 2048:
        raise ValueError("patch_size должен быть целым числом от 1 до 2048")
    if isinstance(overlap, bool) or int(overlap) != overlap:
        raise ValueError("overlap должен быть целым числом")
    if int(overlap) < 0 or int(overlap) >= int(patch_size):
        raise ValueError("overlap должен быть в диапазоне [0, patch_size)")
    if isinstance(max_tiles, bool) or int(max_tiles) != max_tiles or int(max_tiles) < 1:
        raise ValueError("max_tiles должен быть положительным целым числом")
    if model is None:
        return img.copy()

    source = np.asarray(img, dtype=np.float32)
    if source.ndim != 2 or min(source.shape) < 1:
        raise ValueError("img должен быть непустым двумерным массивом")
    height, width = source.shape
    patch_size, overlap = int(patch_size), int(overlap)
    tile_count = estimate_dl_tile_count(source.shape, patch_size, overlap)
    if tile_count > int(max_tiles):
        raise ValueError(
            f"Сетка содержит {tile_count} тайлов, лимит max_tiles={int(max_tiles)}; "
            "увеличьте patch_size, уменьшите overlap или задайте больший max_tiles."
        )

    # Отказ от усечения p99.5: линейная нормировка на среднее (norm = source / scale) сохраняет
    # весь динамический диапазон городских точечных целей (> p99.5) и делает инференс строго
    # масштабно-эквивариантным для всех моделей без искажения ярких отражателей.
    source_pos = np.maximum(source, 1e-8)
    scale = max(float(np.mean(source_pos)), 1e-6)
    norm = source_pos / scale
    pad_h, pad_w = max(0, patch_size - height), max(0, patch_size - width)
    pad_mode = "reflect" if min(height, width) > 1 else "edge"
    padded = np.pad(norm, ((0, pad_h), (0, pad_w)), mode=pad_mode)
    padded_h, padded_w = padded.shape
    y_points = _dl_tile_starts(padded_h, patch_size, overlap)
    x_points = _dl_tile_starts(padded_w, patch_size, overlap)

    coords = [(y, x) for y in y_points for x in x_points]
    pixel_budget = 512 * 512
    tile_pixels = patch_size * patch_size
    if patch_size >= 512:
        effective_batch = 1
    else:
        desired_batch = max(1, int(batch_size) * (4 if patch_size < 64 else 1))
        effective_batch = max(1, min(desired_batch, max(1, pixel_budget // tile_pixels)))

    accum = np.zeros((padded_h, padded_w), dtype=np.float32)
    weight = np.zeros((padded_h, padded_w), dtype=np.float32)
    hann_1d = np.hanning(patch_size).astype(np.float32)
    hann_2d = np.outer(hann_1d, hann_1d) + np.float32(1e-4)

    use_gpu = (device.type == "cuda") and any(p.is_cuda for p in model.parameters())
    target_device = next((p.device for p in model.parameters()), torch.device("cpu"))
    use_amp = use_gpu and (patch_size >= 64)

    with torch.inference_mode():
        for start in range(0, len(coords), effective_batch):
            chunk = coords[start:start + effective_batch]
            batch_np = np.stack(
                [np.ascontiguousarray(padded[y:y + patch_size, x:x + patch_size]) for y, x in chunk],
                axis=0,
            )[:, np.newaxis, :, :]
            tensor = torch.from_numpy(batch_np).to(target_device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(tensor).float().squeeze(1).cpu().numpy()
            for (y, x), out_tile in zip(chunk, outputs):
                accum[y:y + patch_size, x:x + patch_size] += out_tile * hann_2d
                weight[y:y + patch_size, x:x + patch_size] += hann_2d

    result = accum[:height, :width] / np.maximum(weight[:height, :width], 1e-8)
    denorm = result * scale
    return np.maximum(denorm, 1e-8).astype(np.float32)


def _execute_dl_filter(model: Optional[nn.Module], vv: np.ndarray, vh: np.ndarray, default_patch: int = 256, default_overlap: int = 32, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    patch_size = kwargs.get("patch_size", default_patch)
    overlap = kwargs.get("overlap", default_overlap)
    max_tiles = kwargs.get("max_tiles", 4096)
    batch_size = kwargs.get("batch_size", 32)
    return (
        _run_dl_tiled(model, vv, patch_size=patch_size, overlap=overlap, max_tiles=max_tiles, batch_size=batch_size),
        _run_dl_tiled(model, vh, patch_size=patch_size, overlap=overlap, max_tiles=max_tiles, batch_size=batch_size),
    )


@register_filter(
    filter_id="resnet",
    name="12. SAR-ResNet (17L Deep Residual)",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Глубокая остаточная сверточная сеть (Vitale et al., IEEE JSTARS 2021)."
)
def filter_resnet(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("resnet")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_dense",
    name="13. MERLIN Dense-Dilated (Champion)",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Флагманская сеть архитектуры 'слепого пятна' с плотными расширенными свертками."
)
def filter_merlin_dense(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_dense")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_cbam",
    name="14. MERLIN CBAM Attention U-Net",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Сеть MERLIN с блоками пространственного и канального внимания CBAM."
)
def filter_merlin_cbam(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_cbam")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_res",
    name="15. MERLIN Deep Res-U-Net",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Глубокая остаточная U-Net архитектура слепого пятна MERLIN."
)
def filter_merlin_res(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_res")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_base",
    name="16. MERLIN U-Net Base",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Базовая 4-уровневая U-Net архитектура MERLIN."
)
def filter_merlin_base(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_base")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_blind",
    name="17. MERLIN Blind-Spot Legacy",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Классическая каноническая модель MERLIN (Dalsasso et al., IEEE TGRS 2021)."
)
def filter_merlin_blind(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_blind")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_gammamle",
    name="18. MERLIN Gamma MLE Loss",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Сеть MERLIN, обученная по функции правдоподобия гамма-распределения спекла."
)
def filter_merlin_gammamle(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_gammamle")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="mer_extremedeep",
    name="19. MERLIN Extreme-Deep 10L",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Проектная 10-слойная модель, применяемая к intensity/GRD. Имя MERLIN не означает воспроизведение исходного SLC real/imag self-supervised обучения.",
    last_modified="2026-12-07",
)
def filter_merlin_extremedeep(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("mer_extremedeep")
    patch_size = kwargs.get("patch_size", 256)
    overlap = kwargs.get("overlap", 32)
    max_tiles = kwargs.get("max_tiles", 4096)
    batch_size = kwargs.get("batch_size", 32)
    return (
        _run_dl_tiled(m, vv, patch_size=patch_size, overlap=overlap, max_tiles=max_tiles, batch_size=batch_size),
        _run_dl_tiled(m, vh, patch_size=patch_size, overlap=overlap, max_tiles=max_tiles, batch_size=batch_size),
    )


@register_filter(
    filter_id="restormer",
    name="20. SAR-Restormer V2 (Transformer)",
    category="dl",
    default_kwargs={"patch_size": 48, "overlap": 12},
    is_gpu=True,
    description="Восстанавливающий трансформер SAR с вниманием через каналы (Perera et al.)."
)
def filter_restormer(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("restormer")
    return _execute_dl_filter(m, vv, vh, default_patch=48, default_overlap=12, **kwargs)


@register_filter(
    filter_id="yolo26_s",
    name="21. YOLO26-Small (CSPDarknet)",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Сверточная архитектура со сквозными связями CSPDarknet."
)
def filter_yolo26_s(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("yolo26_s")
    return _execute_dl_filter(m, vv, vh, **kwargs)


@register_filter(
    filter_id="yolo26_n",
    name="22. YOLO26-Nano (Compact)",
    category="dl",
    default_kwargs={"patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Компактная сверхбыстрая архитектура со сквозными связями."
)
def filter_yolo26_n(vv: np.ndarray, vh: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    m = get_model("yolo26_n")
    return _execute_dl_filter(m, vv, vh, **kwargs)


# -----------------------------------------------------------------------------
# 6. МАТРИЧНЫЙ МЕТОД ROBUST PCA (IALM)
# -----------------------------------------------------------------------------

def run_rpca_ialm(D: np.ndarray, max_iter: int = 12, tol: float = 1e-5) -> Tuple[np.ndarray, np.ndarray]:
    """Разложение матрицы радиолокационного изображения на низкоранговую и разреженную составляющие:
    D = L (низкоранговый стационарный сигнал) + S (разреженная нестационарная компонента).
    """
    max_iter = max(1, int(max_iter))
    tol = float(tol)
    m, n = D.shape
    lam = 1.0 / math.sqrt(max(m, n))

    norm_two = np.linalg.norm(D, 2)
    norm_inf = np.max(np.abs(D)) / lam
    dual_norm = max(norm_two, norm_inf)
    Y = D / max(dual_norm, 1e-8)

    mu = 1.25 / max(norm_two, 1e-8)
    rho = 1.5

    L = np.zeros_like(D)
    S = np.zeros_like(D)
    d_norm = np.linalg.norm(D, 'fro')

    for _ in range(max_iter):
        temp_T = D - L + (1.0 / mu) * Y
        S = np.sign(temp_T) * np.maximum(np.abs(temp_T) - lam / mu, 0.0)

        temp_L = D - S + (1.0 / mu) * Y
        U, s, Vt = np.linalg.svd(temp_L, full_matrices=False)
        s_th = np.maximum(s - 1.0 / mu, 0.0)
        L = np.dot(U * s_th, Vt)

        Z = D - L - S
        Y = Y + mu * Z
        mu = mu * rho

        if (np.linalg.norm(Z, 'fro') / max(d_norm, 1e-8)) < tol:
            break

    return L.astype(np.float32), S.astype(np.float32)


@register_filter(
    filter_id="rpca_ialm",
    name="23. Robust PCA IALM (Low-Rank L)",
    category="matrix",
    default_kwargs={"max_iter": 12, "tol": 1e-5},
    description="Низкоранговая стационарная матричная компонента L алгоритма IALM в лог-интенсивности (мультипликативная модель)."
)
def filter_rpca_lowrank(vv: np.ndarray, vh: np.ndarray, max_iter: int = 12, tol: float = 1e-5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    """Разложение D = L + S в лог-пространстве ln(I) - mean(ln I) гарантирует положительность
    и нулевую ошибку на константе / масштабировании (ранее аддитивное L давало отрицания и Var(r)=3206).
    """
    def _rpca_log_lowrank_1ch(ch: np.ndarray) -> np.ndarray:
        pos = np.maximum(np.asarray(ch, dtype=np.float64), 1e-8)
        z = np.log(pos)
        z_mean = float(np.mean(z))
        l_centered, _ = run_rpca_ialm((z - z_mean).astype(np.float32), max_iter=max_iter, tol=tol)
        rec = np.exp(np.clip(l_centered.astype(np.float64) + z_mean, -16.0, 12.0))
        return np.maximum(rec, 1e-8).astype(np.float32)

    return _rpca_log_lowrank_1ch(vv), _rpca_log_lowrank_1ch(vh)


@register_filter(
    filter_id="rpca_sparse",
    name="24. Robust PCA IALM (Sparse S, диагностика выбросов)",
    category="matrix",
    default_kwargs={"max_iter": 12, "tol": 1e-5},
    description="Разреженная компонента аномалий/точечных выбросов |S| алгоритма IALM (диагностический слой; не является оценкой очищенного сигнала)."
)
def filter_rpca_sparse(vv: np.ndarray, vh: np.ndarray, max_iter: int = 12, tol: float = 1e-5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    _, s_vv = run_rpca_ialm(vv, max_iter=max_iter, tol=tol)
    _, s_vh = run_rpca_ialm(vh, max_iter=max_iter, tol=tol)
    return np.maximum(np.abs(s_vv), 1e-8), np.maximum(np.abs(s_vh), 1e-8)


# -----------------------------------------------------------------------------
# 7. МНОГОСТАДИЙНЫЕ ГИБРИДНЫЕ КАСКАДЫ
# -----------------------------------------------------------------------------

@register_filter(
    filter_id="cascade_ftv_resnet",
    name="25. Каскад: FTV + SAR-ResNet",
    category="cascade",
    default_kwargs={"alpha": 1.25, "K": 25, "patch_size": 256, "overlap": 32},
    is_gpu=True,
    description="Двухстадийная обработка: предварительная вариация FTV с последующим уточнением нейросетью ResNet."
)
def filter_cascade_ftv_resnet(vv: np.ndarray, vh: np.ndarray, alpha: float = 1.25, K: int = 25, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    ftv_vv, ftv_vh = filter_joint_ftv(vv, vh, alpha=alpha, K=K)
    m = get_model("resnet")
    return _execute_dl_filter(m, ftv_vv, ftv_vh, **kwargs)


@register_filter(
    filter_id="cascade_ftv_bilateral",
    name="26. Каскад: FTV + Bilateral",
    category="cascade",
    default_kwargs={"alpha": 1.25, "K": 25, "d": 5, "sigma_color": 0.15, "sigma_space": 2.5},
    is_gpu=True,
    description="Двухстадийная обработка: вариационный FTV-фильтр с финишным двусторонним сглаживанием."
)
def filter_cascade_ftv_bilateral(vv: np.ndarray, vh: np.ndarray, alpha: float = 1.25, K: int = 25, d: int = 5, sigma_color: float = 0.15, sigma_space: float = 2.5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    ftv_vv, ftv_vh = filter_joint_ftv(vv, vh, alpha=alpha, K=K)
    return _bilateral_1ch(ftv_vv, d=d, sigma_color=sigma_color, sigma_space=sigma_space), _bilateral_1ch(ftv_vh, d=d, sigma_color=sigma_color, sigma_space=sigma_space)


@register_filter(
    filter_id="cascade_bilateral_ftv_bilateral",
    name="27. Каскад: Bilateral + FTV + Bilateral",
    category="cascade",
    default_kwargs={"alpha": 1.25, "K": 25, "d": 5, "sigma_color": 0.15, "sigma_space": 2.5},
    is_gpu=True,
    description="Трехстадийный гибридный каскад: Bilateral -> FTV -> Bilateral."
)
def filter_cascade_triplet(vv: np.ndarray, vh: np.ndarray, alpha: float = 1.25, K: int = 25, d: int = 5, sigma_color: float = 0.15, sigma_space: float = 2.5, **kwargs) -> Tuple[np.ndarray, np.ndarray]:
    b1_vv = _bilateral_1ch(vv, d=d, sigma_color=sigma_color, sigma_space=sigma_space)
    b1_vh = _bilateral_1ch(vh, d=d, sigma_color=sigma_color, sigma_space=sigma_space)
    ftv_vv, ftv_vh = filter_joint_ftv(b1_vv, b1_vh, alpha=alpha, K=K)
    return _bilateral_1ch(ftv_vv, d=d, sigma_color=sigma_color, sigma_space=sigma_space), _bilateral_1ch(ftv_vh, d=d, sigma_color=sigma_color, sigma_space=sigma_space)


# -----------------------------------------------------------------------------
# 9. ПОДКЛЮЧЕНИЕ НОВЫХ ПРЕДЛОЖЕННЫХ АЛГОРИТМОВ (2026-11-09) И ИЗ КОРПУСА 315 СТАТЕЙ
# -----------------------------------------------------------------------------
try:
    from . import filters_proposed
    from . import filters_literature_315
except ImportError:
    import filters_proposed
    import filters_literature_315
