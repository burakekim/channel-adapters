"""Label-free adaptation of the whole network (round 3, priority 1).

Before any label is used, every parameter of the adapted model (input option and backbone) is trained for
``lf_steps`` on the unlabeled training images with one of these objectives:

distill        a frozen copy of the RGB-pretrained model sees R, G, B; the student sees all bands; 1 - cosine
               between their pooled features.
distill-patch  the same at every spatial position (ResNet) or patch token (ViT).
bandpred       a random half of the non-RGB bands is set to its mean (0 after z-scoring); a linear decoder on
               the final feature map predicts every band at native resolution; MSE on the hidden bands.
maskpatch      half of the input cells (aligned with the feature grid) are masked in every band; the decoder
               predicts all bands there; MSE on the masked cells.
consist        two views with independently dropped bands (each band p = 0.3, at least two kept) and
               independent flips / rotations; BYOL: the student's projection + predictor matches an EMA
               teacher's projection of the other view (symmetric).
consist-anchor consist + distill (RGB teacher on the undropped image), weights 1 and 1.
distill+bandpred  the sum of the two.

``lf_rgb_only`` hides the non-RGB bands from every view (the control that adapts to the image domain only).
Checkpoints are written once per configuration and seed, and loaded by the downstream runs.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DATA_ROOT
from .models import first_layer_module, first_layer_name, set_submodule

OBJECTIVES = ("distill", "distill-patch", "bandpred", "maskpatch", "consist", "consist-anchor", "distill+bandpred")
CKPT_DIR = DATA_ROOT / "lf_ckpt"


def ckpt_path(cfg) -> Path:
    tag = f"{cfg.dataset}_{cfg.model.split('.')[0]}_{cfg.adapter}_{cfg.lf_obj}{cfg.lf_steps}_lr{cfg.lf_lr:g}"
    if cfg.lf_rgb_only:
        tag += "_rgbonly"
    if cfg.lf_pool != "train":
        tag += f"_pool-{cfg.lf_pool}"
    return CKPT_DIR / f"{tag}_s{cfg.seed}.pt"


# ----------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------
def tokens(model, f: torch.Tensor) -> torch.Tensor:
    """(B, L, C) spatial features from forward_features: ResNet maps or ViT patch tokens."""
    if f.ndim == 4:
        return f.flatten(2).transpose(1, 2)
    return f[:, getattr(model, "num_prefix_tokens", 1):]


def grid_side(model, f: torch.Tensor) -> int:
    return f.shape[-1] if f.ndim == 4 else int(math.isqrt(tokens(model, f).shape[1]))


def pooled(model, f: torch.Tensor) -> torch.Tensor:
    return model.forward_head(f, pre_logits=True)


def cells(x: torch.Tensor, side: int) -> torch.Tensor:
    """(B, N, H, W) -> (B, side*side, N*p*p): the native-resolution pixels under each feature cell."""
    b, n, h, w = x.shape
    p = h // side
    x = x[:, :, : side * p, : side * p].reshape(b, n, side, p, side, p)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, side * side, n * p * p)


def cos_loss(a, b):
    return (1 - F.cosine_similarity(a.float(), b.float(), dim=-1)).mean()


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Linear(h, o))


# ----------------------------------------------------------------------------
# the phase
# ----------------------------------------------------------------------------
def labelfree(cfg, model, teacher, train_x, rgb, augment, resize) -> dict:
    """Train ``model`` (all parameters) without labels; ``teacher`` is the untouched RGB model (frozen)."""
    t0 = time.time()
    device = train_x.device
    n_bands = train_x.shape[1]
    rgb = list(rgb)
    others = [i for i in range(n_bands) if i not in set(rgb)]
    obj = cfg.lf_obj
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        f0 = model.forward_features(resize(train_x[:2].float(), cfg.img_size))
    side, width = grid_side(model, f0), tokens(model, f0).shape[-1]
    dim = pooled(model, f0).shape[-1]
    native = train_x.shape[-1]
    p = native // side
    aux = nn.ModuleDict()
    if "bandpred" in obj or obj == "maskpatch":
        aux["dec"] = nn.Linear(width, n_bands * p * p)
    if obj.startswith("consist"):
        aux["proj"] = mlp(dim, 1024, 256)
        aux["pred"] = mlp(256, 1024, 256)
    aux = aux.to(device)
    ema = None
    if obj.startswith("consist"):
        ema = copy.deepcopy(nn.ModuleDict({"net": model, "proj": aux["proj"]})).eval()
        for q in ema.parameters():
            q.requires_grad_(False)

    params = list(model.parameters()) + list(aux.parameters())
    for q in params:
        q.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg.lf_lr, weight_decay=cfg.weight_decay)
    steps = cfg.lf_steps
    warm = max(1, round(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    n = len(train_x)
    g = torch.Generator(device=device).manual_seed(cfg.seed)
    losses = []

    def hide_extra(x):
        if cfg.lf_rgb_only and others:
            x = x.clone()
            x[:, others] = 0
        return x

    def drop_bands(x, p_drop=0.3):
        keep = (torch.rand(x.shape[0], n_bands, 1, 1, device=device, generator=g) >= p_drop).to(x.dtype)
        few = keep.sum(1, keepdim=True) < 2                       # keep at least two bands
        keep = torch.where(few, torch.ones_like(keep), keep)
        return x * keep

    model.train()
    for step in range(steps):
        idx = torch.randint(0, n, (min(cfg.batch_size, n),), device=device, generator=g)
        x32 = hide_extra(augment(train_x[idx].float()))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = 0.0
            if obj in ("distill", "distill-patch", "distill+bandpred", "consist-anchor"):
                with torch.no_grad():
                    ft = teacher.forward_features(resize(x32[:, rgb], cfg.img_size))
                fs = model.forward_features(resize(x32, cfg.img_size))
                if obj == "distill-patch":
                    loss = loss + cos_loss(tokens(model, fs), tokens(teacher, ft))
                else:
                    loss = loss + cos_loss(pooled(model, fs), pooled(teacher, ft))
            if obj in ("bandpred", "distill+bandpred", "maskpatch"):
                if obj == "maskpatch":
                    m = (torch.rand(x32.shape[0], side * side, device=device, generator=g) < 0.5)
                    mpix = m.reshape(-1, 1, side, 1, side, 1).expand(-1, n_bands, -1, p, -1, p)
                    mpix = mpix.reshape(x32.shape[0], n_bands, side * p, side * p)
                    xin = x32.clone()
                    xin[:, :, : side * p, : side * p] = xin[:, :, : side * p, : side * p].masked_fill(mpix, 0)
                else:
                    hid = torch.zeros(x32.shape[0], n_bands, 1, 1, device=device, dtype=torch.bool)
                    # hide a random half of the non-RGB bands (at least one); with lf_rgb_only there are none to
                    # hide, so one of R, G, B is hidden and predicted from the other two instead
                    cand = list(rgb) if cfg.lf_rgb_only else others
                    if cand:
                        frac = 0.0 if cfg.lf_rgb_only else 0.5
                        r = torch.rand(x32.shape[0], len(cand), device=device, generator=g) < frac
                        r[torch.arange(len(r)), torch.randint(0, len(cand), (len(r),), device=device, generator=g)] = True
                        hid[:, cand, 0, 0] = r
                    xin = x32.masked_fill(hid, 0)
                fz = model.forward_features(resize(xin, cfg.img_size))
                pred = aux["dec"](tokens(model, fz)).float()                    # (B, L, N*p*p)
                tgt = cells(x32.float(), side)
                if obj == "maskpatch":
                    w = m[..., None].float()
                    loss = loss + ((pred - tgt) ** 2 * w).sum() / (w.sum() * tgt.shape[-1]).clamp_min(1)
                else:
                    wb = hid[:, :, 0, 0].float()                                   # (B, N)
                    wb = wb[:, None, :, None].expand(-1, side * side, -1, p * p).reshape(pred.shape)
                    loss = loss + ((pred - tgt) ** 2 * wb).sum() / wb.sum().clamp_min(1)
            if obj.startswith("consist"):
                v1, v2 = drop_bands(augment(x32)), drop_bands(augment(x32))
                s1 = aux["pred"](aux["proj"](pooled(model, model.forward_features(resize(v1, cfg.img_size)))))
                s2 = aux["pred"](aux["proj"](pooled(model, model.forward_features(resize(v2, cfg.img_size)))))
                with torch.no_grad():
                    t1 = ema["proj"](pooled(ema["net"], ema["net"].forward_features(resize(v1, cfg.img_size))))
                    t2 = ema["proj"](pooled(ema["net"], ema["net"].forward_features(resize(v2, cfg.img_size))))
                loss = loss + cos_loss(s1, t2) + cos_loss(s2, t1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        if ema is not None:
            tau = 1 - (1 - 0.99) * (math.cos(math.pi * step / steps) + 1) / 2
            with torch.no_grad():
                for pe, ps in zip(ema["net"].parameters(), model.parameters()):
                    pe.mul_(tau).add_(ps.detach(), alpha=1 - tau)
                for pe, ps in zip(ema["proj"].parameters(), aux["proj"].parameters()):
                    pe.mul_(tau).add_(ps.detach(), alpha=1 - tau)
                for be, bs in zip(ema["net"].buffers(), model.buffers()):
                    be.copy_(bs)
        if step % 50 == 0 or step == steps - 1:
            losses.append(round(float(loss.detach()), 5))
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(f"label-free loss diverged at step {step}")
    model.eval()
    for q in model.parameters():
        q.requires_grad_(True)
    return {"lf_loss_curve": losses, "lf_time_s": time.time() - t0}


# ----------------------------------------------------------------------------
# diagnostics after the phase
# ----------------------------------------------------------------------------
def rgb_through_original(model, original, rgb) -> nn.Module:
    """The adapted backbone fed R, G, B through the untouched pretrained first layer (forgetting check)."""
    from .adapters import BandSelect
    m = copy.deepcopy(model)
    set_submodule(m, first_layer_name(m), BandSelect(copy.deepcopy(original), list(rgb)))
    return m


@torch.no_grad()
def extra_band_sensitivity(model, x, rgb, img_size, resize) -> float:
    """Mean relative change of the pooled features when the non-RGB bands are mean-imputed."""
    n_bands = x.shape[1]
    others = [i for i in range(n_bands) if i not in set(rgb)]
    if not others:
        return 0.0
    model.eval()
    xs = resize(x.float(), img_size)
    x0 = xs.clone()
    x0[:, others] = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a = pooled(model, model.forward_features(xs)).float()
        b = pooled(model, model.forward_features(x0)).float()
    return float(((a - b).norm(dim=1) / a.norm(dim=1).clamp_min(1e-8)).mean())
