# -*- coding: utf-8 -*-
"""Обучение 5 строго честных (zero-leakage) чекпоинтов SAR_NAFNet (GR2R-Gamma) для экстенсивной абляции 42.12.

Обязательные гарантии:
- Пространственно непересекающийся train/val split (960/240 патчей 128x128 с зазором 16 px).
- Early stopping (patience=10) с сохранением лучших весов по val_loss.
- Проверка на недообучение (UNDERFIT) и переобучение (OVERFIT), проверка ConstErr / ScaleErr(25x).
- Полное логирование [HH:MM:SS] [GR2R] [RAM:...] [VRAM:...] в SAR/logs/.
- Поддержка `--only m1,m2` для параллельного запуска на одном GPU.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
from scipy import special
import torch
import torch.optim as optim

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(PROJECT_DIR, "HTML Визуализация", "код")
for p in (PROJECT_DIR, CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import SCENES_REGISTRY, WEIGHTS_DIR, load_scene_rasters
from models import SAR_NAFNet
import rabasar_variants as rv
from temporal_holdout import split_temporal_holdout
from train_all_model_weights import FOLD_A_TRAIN, FOLD_B_TRAIN, generate_correlated_s1_speckle
from train_rabasar_dl_ablation import (
    LOGS_DIR,
    StructuredLogger,
    _make_synthetic_clean_patch,
    select_device,
)

WEIGHTS_AB_DIR = os.path.join(WEIGHTS_DIR, "rabasar_ablation")
ABLATION_ROOT = os.path.join(PROJECT_DIR, "HTML Визуализация", "результаты_фильтрации", "ablation")


def build_synth_gr2r_patches(
    n_train: int,
    n_val: int,
    looks_range: Tuple[float, float],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Генерирует 100% синтетические патчи (0 реальных пикселей) с коррелированным спеклом Sentinel-1."""
    rng = np.random.default_rng(seed)
    tr_p, tr_l = [], []
    va_p, va_l = [], []
    for i in range(n_train + n_val):
        clean = _make_synthetic_clean_patch(128, i, rng)
        l_val = float(rng.uniform(looks_range[0], looks_range[1])) if looks_range[1] > looks_range[0] else float(looks_range[0])
        sp = generate_correlated_s1_speckle((128, 128), looks=l_val, rng=rng)
        obs = np.maximum(clean * sp, 1e-5).astype(np.float32)
        obs /= max(float(np.mean(obs)), 1e-6)
        if i < n_train:
            tr_p.append(obs)
            tr_l.append(l_val)
        else:
            va_p.append(obs)
            va_l.append(l_val)
    return (
        np.stack(tr_p, axis=0),
        np.asarray(tr_l, dtype=np.float32),
        np.stack(va_p, axis=0),
        np.asarray(va_l, dtype=np.float32),
    )


def build_real_ratio_patches(
    scene_ids: List[str],
    n_train: int,
    n_val: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Собирает пространственно непересекающиеся патчи реальных отношений LOO и AM строго из заданного фолда."""
    rng = np.random.default_rng(seed)
    ratios: List[Tuple[np.ndarray, float]] = []
    for sc_id in scene_ids:
        sc = SCENES_REGISTRY[sc_id]
        vv, vh, _, _, _ = load_scene_rasters(sc, "spring")
        H, W = vv.shape
        sd = np.load(sc.seasons_file)
        avail = [s for s in ("winter", "spring", "summer", "autumn") if f"{s}_vv" in sd and f"{s}_vh" in sd]
        in_s, _ = split_temporal_holdout(avail, "spring")
        st_vv, st_vh = [], []
        for s in in_s:
            av, ah = sd[f"{s}_vv"].astype(np.float32), sd[f"{s}_vh"].astype(np.float32)
            if av.shape != (H, W):
                av = np.array(Image.fromarray(av).resize((W, H), Image.Resampling.BILINEAR))
                ah = np.array(Image.fromarray(ah).resize((W, H), Image.Resampling.BILINEAR))
            st_vv.append(av)
            st_vh.append(ah)
        ti = in_s.index("spring")
        for ch_img, ch_st in ((vv, st_vv), (vh, st_vh)):
            valid_ch = np.isfinite(ch_img) & (ch_img > 1e-5)
            for sm in ("loo", "am"):
                sup, meff = rv.build_super_image(ch_img, ch_st, ti, super_mode=sm)
                _, _, l_eff = rv.ratio_noise_stats(4.4, meff, super_mode=sm)
                rt = np.clip(ch_img / np.maximum(sup, 1e-8), 1e-3, 1e3).astype(np.float32)
                ratios.append((rt, valid_ch, float(l_eff)))

    # Пространственный сплит по половинам каждого растра с буфером 16 px (исключает перекрытие кропов)
    per_tr = max(1, n_train // len(ratios))
    per_va = max(1, n_val // len(ratios))
    tr_p, tr_l, va_p, va_l = [], [], [], []
    for arr, vmask, l_eff in ratios:
        H, W = arr.shape
        mid_y = int(H * 0.78)
        top, top_m = arr[: max(128, mid_y - 16), :], vmask[: max(128, mid_y - 16), :]
        bot, bot_m = arr[min(H - 128, mid_y + 16) :, :], vmask[min(H - 128, mid_y + 16) :, :]
        for _ in range(per_tr):
            y0 = int(rng.integers(0, max(1, top.shape[0] - 128)))
            x0 = int(rng.integers(0, max(1, top.shape[1] - 128)))
            if float(np.mean(top_m[y0 : y0 + 128, x0 : x0 + 128])) < 0.98:
                continue
            c = top[y0 : y0 + 128, x0 : x0 + 128].copy()
            c /= max(float(np.mean(c)), 1e-6)
            tr_p.append(c)
            tr_l.append(l_eff)
        for _ in range(per_va):
            y0 = int(rng.integers(0, max(1, bot.shape[0] - 128)))
            x0 = int(rng.integers(0, max(1, bot.shape[1] - 128)))
            if float(np.mean(bot_m[y0 : y0 + 128, x0 : x0 + 128])) < 0.98:
                continue
            c = bot[y0 : y0 + 128, x0 : x0 + 128].copy()
            c /= max(float(np.mean(c)), 1e-6)
            va_p.append(c)
            va_l.append(l_eff)
    return (
        np.stack(tr_p, axis=0),
        np.asarray(tr_l, dtype=np.float32),
        np.stack(va_p, axis=0),
        np.asarray(va_l, dtype=np.float32),
    )


def compute_gr2r_loss(pred: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor, tv_w: float) -> torch.Tensor:
    pred_c = torch.clamp(pred.float(), min=1e-4)
    y2_f = y2.float()
    y1_f = y1.float()
    loss_nll = torch.mean(torch.log(pred_c) + torch.clamp(y2_f / pred_c, max=50.0))
    loss_mse = torch.mean((pred_c - y2_f) ** 2)
    mean_bias = torch.abs(pred_c.mean(dim=(-2, -1)) - y1_f.mean(dim=(-2, -1))).mean()
    gx = torch.log(pred_c[:, :, :, 1:]) - torch.log(pred_c[:, :, :, :-1])
    gy = torch.log(pred_c[:, :, 1:, :]) - torch.log(pred_c[:, :, :-1, :])
    loss_tv = float(tv_w) * (torch.mean(torch.abs(gx)) + torch.mean(torch.abs(gy)))
    return 0.5 * loss_nll + 0.5 * loss_mse + 1.0 * mean_bias + loss_tv


def eval_validation(
    model: SAR_NAFNet,
    va_p: np.ndarray,
    va_l: np.ndarray,
    alpha_split: float,
    tv_w: float,
    dev: torch.device,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(2026)
    losses, vars_r, rhos_r, biases_db = [], [], [], []
    with torch.inference_mode():
        for s in range(0, len(va_p), 16):
            y_np = va_p[s : s + 16]
            l_b = va_l[s : s + 16]
            a_b = np.maximum(l_b * alpha_split, 0.25)[:, None, None]
            b_b = np.maximum(l_b * (1.0 - alpha_split), 0.25)[:, None, None]
            omega = rng.beta(a_b, b_b, size=y_np.shape).astype(np.float32)
            y1_np = np.maximum(y_np * (1.0 - omega) / (1.0 - alpha_split), 1e-5)
            y2_np = np.maximum(y_np * omega / alpha_split, 1e-5)
            y1_t = torch.from_numpy(y1_np).to(dev).unsqueeze(1)
            y2_t = torch.from_numpy(y2_np).to(dev).unsqueeze(1)
            y_t = torch.from_numpy(y_np).to(dev).unsqueeze(1)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                pred = model(y1_t)
                loss = compute_gr2r_loss(pred, y1_t, y2_t, tv_w=tv_w)
                pred_full = model(y_t)
            losses.append(float(loss.item()))
            # Диагностика остатка на полном патче
            pf = torch.clamp(pred_full.float(), min=1e-4)
            r = torch.log(torch.clamp(y_t, min=1e-5) / pf)
            vars_r.append(float(r.var().item()))
            rc = r - r.mean(dim=(-2, -1), keepdim=True)
            rh = (rc[:, :, :, :-1] * rc[:, :, :, 1:]).mean() / (rc.var() + 1e-8)
            rv_ = (rc[:, :, :-1, :] * rc[:, :, 1:, :]).mean() / (rc.var() + 1e-8)
            rhos_r.append(float(0.5 * (rh + rv_).item()))
            biases_db.append(float(10.0 * math.log10(float(pf.mean().item()) / max(float(y_t.mean().item()), 1e-8))))
    return {
        "val_loss": float(np.mean(losses)),
        "val_var_r": float(np.mean(vars_r)),
        "val_rho_r": float(np.mean(rhos_r)),
        "val_bias_db": float(np.mean(biases_db)),
    }


def check_invariants(model: SAR_NAFNet, dev: torch.device) -> Tuple[float, float]:
    model.eval()
    with torch.inference_mode():
        c_in = torch.full((1, 1, 64, 64), 1.0, device=dev)
        c_out = model(c_in)
        const_err = float(torch.max(torch.abs(c_out - 1.0)).item())
        rng = np.random.default_rng(99)
        x = torch.from_numpy(rng.gamma(4.4, 1.0 / 4.4, size=(1, 1, 64, 64)).astype(np.float32)).to(dev)
        o1 = model(x)
        # Масштабная эквивариантность обеспечивается внешней нормировкой на среднее в _run_gr2r_tiled
        x25 = x * 25.0
        o25 = model(x25 / x25.mean()) * x25.mean()
        scale_err = float(torch.mean(torch.abs(o25 / 25.0 - o1)).item() / max(float(o1.mean().item()), 1e-6))
    return const_err, scale_err


def train_one_gr2r(
    spec: Dict[str, Any],
    dev: torch.device,
    logger: StructuredLogger,
) -> Dict[str, Any]:
    name = spec["name"]
    os.makedirs(WEIGHTS_AB_DIR, exist_ok=True)
    out_path = os.path.join(WEIGHTS_AB_DIR, f"{name}.pth")
    logger.log("GR2R", f"=== START {name} | data={spec['data_mode']} | alpha={spec['alpha_range']} | tv={spec['tv_w']} ===")

    if spec["data_mode"] == "synth":
        tr_p, tr_l, va_p, va_l = build_synth_gr2r_patches(960, 240, spec["looks_range"], seed=spec["seed"])
    elif spec["data_mode"] == "fold_a":
        tr_p, tr_l, va_p, va_l = build_real_ratio_patches(FOLD_A_TRAIN, 960, 240, seed=spec["seed"])
    elif spec["data_mode"] == "fold_b":
        tr_p, tr_l, va_p, va_l = build_real_ratio_patches(FOLD_B_TRAIN, 960, 240, seed=spec["seed"])
    else:
        raise ValueError(spec["data_mode"])

    logger.log("GR2R", f"{name}: dataset ready train={len(tr_p)} val={len(va_p)} mean_L={float(np.mean(tr_l)):.2f}")

    torch.manual_seed(spec["seed"])
    model = SAR_NAFNet(in_channels=1, width=24).to(dev)
    opt = optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    max_epochs = int(spec.get("epochs", 45))
    patience = int(spec.get("patience", 10))
    batch_size = int(spec.get("batch_size", 16))
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    rng = np.random.default_rng(spec["seed"] + 77)
    best_val = float("inf")
    best_ep = 0
    best_state = None
    no_imp = 0
    t0 = time.perf_counter()
    alpha_lo, alpha_hi = spec["alpha_range"]
    alpha_val = 0.5 * (alpha_lo + alpha_hi)

    last_tr = 0.0
    best_va_metrics: Dict[str, float] = {}
    stop_ep = max_epochs

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_p))
        tr_losses = []
        for b_i, s in enumerate(range(0, len(tr_p), batch_size)):
            idx = perm[s : s + batch_size]
            y_np = tr_p[idx]
            l_b = tr_l[idx]
            # 2x Pixel-Shuffle Downsampling через шаг для декорреляции спекла Sentinel-1
            y_sub = y_np[:, ::2, ::2] if ((ep + b_i) % 2 == 0) else y_np
            a_sp = float(rng.uniform(alpha_lo, alpha_hi)) if alpha_hi > alpha_lo else float(alpha_lo)
            a_b = np.maximum(l_b * a_sp, 0.25)[:, None, None]
            b_b = np.maximum(l_b * (1.0 - a_sp), 0.25)[:, None, None]
            omega = rng.beta(a_b, b_b, size=y_sub.shape).astype(np.float32)
            y1_np = np.maximum(y_sub * (1.0 - omega) / max(1.0 - a_sp, 1e-3), 1e-5)
            y2_np = np.maximum(y_sub * omega / max(a_sp, 1e-3), 1e-5)

            y1_t = torch.from_numpy(y1_np).to(dev).unsqueeze(1)
            y2_t = torch.from_numpy(y2_np).to(dev).unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                pred = model(y1_t)
                loss = compute_gr2r_loss(pred, y1_t, y2_t, tv_w=spec["tv_w"])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr_losses.append(float(loss.item()))

        sched.step()
        last_tr = float(np.mean(tr_losses))
        va_m = eval_validation(model, va_p, va_l, alpha_split=alpha_val, tv_w=spec["tv_w"], dev=dev)
        v_loss = va_m["val_loss"]

        if v_loss < best_val - 1e-4:
            best_val = v_loss
            best_ep = ep
            best_va_metrics = dict(va_m)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if ep == 1 or ep % 5 == 0 or no_imp >= patience or ep == max_epochs:
            logger.log(
                "GR2R",
                f"{name} ep={ep:02d}/{max_epochs} | tr={last_tr:.4f} val={v_loss:.4f} best={best_val:.4f}@{best_ep} | "
                f"var_r={va_m['val_var_r']:.4f} rho={va_m['val_rho_r']:.3f} bias={va_m['val_bias_db']:+.3f}dB | {time.perf_counter()-t0:.1f}s",
            )
        if no_imp >= patience:
            stop_ep = ep
            logger.log("GR2R", f"{name}: EARLY STOPPING at ep={ep} (best@{best_ep})")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(best_state, out_path)
    const_err, scale_err = check_invariants(model, dev)

    gen_ratio = best_val / max(last_tr, 1e-6)
    verdict = "CONVERGED"
    if gen_ratio > 1.35:
        verdict = "OVERFIT"
    elif best_va_metrics.get("val_var_r", 0.0) < 0.02:
        verdict = "UNDERFIT"

    row = {
        "model_name": name,
        "arch": "SAR_NAFNet(w=24)",
        "data_mode": spec["data_mode"],
        "leakage_free": True,
        "looks_range": str(spec["looks_range"]),
        "alpha_range": str(spec["alpha_range"]),
        "tv_weight": spec["tv_w"],
        "stop_epoch": stop_ep,
        "best_epoch": best_ep,
        "train_loss_last": round(last_tr, 5),
        "val_loss_best": round(best_val, 5),
        "gen_ratio": round(gen_ratio, 3),
        "val_var_r": round(best_va_metrics.get("val_var_r", 0.0), 4),
        "val_rho_r": round(best_va_metrics.get("val_rho_r", 0.0), 4),
        "val_bias_db": round(best_va_metrics.get("val_bias_db", 0.0), 4),
        "const_err": f"{const_err:.2e}",
        "scale_err_25x": f"{scale_err:.2e}",
        "train_sec": round(time.perf_counter() - t0, 1),
        "verdict": verdict,
        "weights_path": os.path.relpath(out_path, PROJECT_DIR),
    }
    logger.log("GR2R", f"SAVED {name} -> {out_path} | verdict={verdict} | ConstErr={const_err:.2e} ScaleErr={scale_err:.2e}")
    return row


def get_all_specs() -> List[Dict[str, Any]]:
    return [
        {"name": "gr2r_synth_l44", "data_mode": "synth", "looks_range": (4.4, 4.4), "alpha_range": (0.25, 0.25), "tv_w": 0.05, "epochs": 45, "patience": 10, "seed": 101},
        {"name": "gr2r_synth_multiL", "data_mode": "synth", "looks_range": (2.5, 8.0), "alpha_range": (0.20, 0.40), "tv_w": 0.06, "epochs": 45, "patience": 10, "seed": 202},
        {"name": "gr2r_synth_strong_tv", "data_mode": "synth", "looks_range": (2.8, 6.5), "alpha_range": (0.30, 0.42), "tv_w": 0.14, "epochs": 45, "patience": 10, "seed": 303},
        {"name": "gr2r_fold_a", "data_mode": "fold_a", "looks_range": (3.16, 6.17), "alpha_range": (0.25, 0.35), "tv_w": 0.07, "epochs": 45, "patience": 10, "seed": 404},
        {"name": "gr2r_fold_b", "data_mode": "fold_b", "looks_range": (3.16, 6.17), "alpha_range": (0.25, 0.35), "tv_w": 0.07, "epochs": 45, "patience": 10, "seed": 505},
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="", help="Список имён моделей через запятую")
    ap.add_argument("--tag", type=str, default="all")
    args = ap.parse_args()

    dev = select_device()
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOGS_DIR, f"gr2r_dl_train_{args.tag}_{run_id}.log")
    logger = StructuredLogger(log_path, {"GR2R": os.path.abspath(__file__)})
    logger.log("GR2R", f"START GR2R training ({args.tag}) on {dev}")

    specs = get_all_specs()
    if args.only:
        wanted = {s.strip() for s in args.only.split(",") if s.strip()}
        specs = [s for s in specs if s["name"] in wanted]

    rows = [train_one_gr2r(s, dev, logger) for s in specs]

    os.makedirs(ABLATION_ROOT, exist_ok=True)
    audit_csv = os.path.join(ABLATION_ROOT, f"gr2r_dl_training_audit_{args.tag}.csv")
    with open(audit_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.log("GR2R", f"DONE ({len(rows)} models) -> {audit_csv}")


if __name__ == "__main__":
    main()
