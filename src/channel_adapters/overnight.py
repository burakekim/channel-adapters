"""Protocols for the overnight study (2026-11-27).

frozen        Caleb's frozen-encoder protocol: the network stays frozen in eval mode
              (BatchNorm keeps its ImageNet statistics); the adapter and a linear head are
              trained for a fixed number of steps (485 = 5 epochs of Similar-but-Different
              at 100%, whatever the label budget), then the head is refitted as a
              logistic regression on the frozen features. ``schedule="alternating"``
              instead fits the head first and alternates five rounds of adapter training
              through the fixed head with exact head refits.
bnstat        ResNet only: re-estimate BatchNorm running statistics on the adapted
              multispectral training images, then probe (no gradient step).
normtune      fine-tune schedule, but only normalisation layers + first layer + head train.
stage1tune    fine-tune schedule, but only the first stage (ResNet stem + layer1) or first
              block (ViT patch embedding, tokens and block 0) + first layer + head train.
lora<r>       ViT: rank-r LoRA on every attention qkv and output projection + first layer + head.

Also: label-free calibration of the adapter before any of the above (``calib_mode``),
and first-layer diagnostics against the untouched RGB layer (``first_layer_diag``).
"""

from __future__ import annotations

import math
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters_overnight import adapter_parameters
from .diagnostics import linear_cka
from .models import first_layer_module, head_parameters

PARTIAL_MODES = ("normtune", "stage1tune")
L2_FINE = tuple(float(v) for v in np.logspace(-6, 1, 15))


def is_partial(mode: str) -> bool:
    return mode in PARTIAL_MODES or re.fullmatch(r"lora\d+", mode) is not None


# ----------------------------------------------------------------------------
# diagnostics
# ----------------------------------------------------------------------------
@torch.no_grad()
def first_layer_diag(model, original: nn.Module, x: torch.Tensor, rgb) -> dict:
    """First-layer outputs of the adapted model on all bands against the untouched RGB layer on
    R, G, B of the same images: per-channel log variance ratio and standardised mean shift
    (averaged over channels), and linear CKA over (pixel, channel) samples."""
    stem = first_layer_module(model)
    with torch.autocast("cuda", enabled=False):
        a = stem(x.float()).float()
        r = original(x[:, list(rgb)].float()).float()
        if a.shape != r.shape:            # vit-extra-tokens: compare the RGB half of the joined token map
            a = a[..., :r.shape[-1]]
    dims = (0, 2, 3)
    lvr = torch.log(a.var(dims).clamp_min(1e-12) / r.var(dims).clamp_min(1e-12))
    shift = (a.mean(dims) - r.mean(dims)) / r.std(dims).clamp_min(1e-6)
    pa = a.permute(0, 2, 3, 1).reshape(-1, a.shape[1])
    pr = r.permute(0, 2, 3, 1).reshape(-1, r.shape[1])
    g = torch.Generator(device=pa.device).manual_seed(0)
    idx = torch.randperm(pa.shape[0], generator=g, device=pa.device)[:8192]
    return {"log_var_ratio_mean": float(lvr.mean()), "log_var_ratio_abs_mean": float(lvr.abs().mean()),
            "mean_shift_abs_mean": float(shift.abs().mean()), "cka": linear_cka(pa[idx], pr[idx])}


# ----------------------------------------------------------------------------
# logistic-regression head
# ----------------------------------------------------------------------------
def fit_logreg(x, y, n_classes, l2, iters=300):
    w = torch.zeros(x.shape[1], n_classes, device=x.device, requires_grad=True)
    b = torch.zeros(n_classes, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-6, tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + 0.5 * l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def select_logreg(ftr, ytr, fva, yva, fte, yte, n_classes, grid=L2_FINE) -> dict:
    """Standardise on the training features, pick the penalty on validation, score on test."""
    mu, sd = ftr.mean(0, keepdim=True), ftr.std(0, keepdim=True).clamp_min(1e-6)
    xtr, xva, xte = ((a - mu) / sd for a in (ftr, fva, fte))
    best = None
    for l2 in grid:
        w, b = fit_logreg(xtr, ytr, n_classes, l2)
        va = ((xva @ w + b).argmax(1) == yva).float().mean().item()
        if best is None or va > best["val_acc"]:
            te = ((xte @ w + b).argmax(1) == yte).float().mean().item()
            best = {"val_acc": va, "test_acc": te, "l2": l2, "w": w, "b": b, "mu": mu, "sd": sd}
    return best


def set_head_from_logreg(model, fit) -> None:
    """Write the standardised logistic regression into the model's linear head."""
    head = model.get_classifier()
    w, b, mu, sd = fit["w"], fit["b"], fit["mu"][0], fit["sd"][0]
    with torch.no_grad():
        head.weight.copy_((w / sd[:, None]).T)
        head.bias.copy_(b - (mu / sd) @ w)


# ----------------------------------------------------------------------------
# training helpers
# ----------------------------------------------------------------------------
def _train_steps(model, params, steps, lr, train, cfg, augment, resize, rgb=None, band_dropout=None,
                 loss_fn=None, weight_decay=None, shared=None) -> list:
    if not params or steps <= 0:
        return []
    on = {id(p) for p in params}
    for p in model.parameters():
        p.requires_grad_(id(p) in on)
    if shared is not None:                 # an optimizer and schedule that continue across calls
        opt, sched = shared
    else:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.weight_decay if weight_decay is None else weight_decay)
        warm = max(1, round(cfg.lr_warmup_frac * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    n = len(train.y)
    losses = []
    model.eval()
    for step in range(steps):
        idx = torch.randint(0, n, (min(cfg.batch_size, n),), device=train.x.device)
        x = resize(augment(train.x[idx]), cfg.img_size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(x, idx) if loss_fn else F.cross_entropy(model(x), train.y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps - 1:
            losses.append(loss.item())
    for p in model.parameters():
        p.requires_grad_(False)
    return losses


def frozen(cfg, model, splits, ds, features, augment, resize) -> dict:
    t0 = time.time()
    train, val, test = splits["train"], splits["val"], splits["test"]
    device = train.x.device
    n_classes = len(ds.classes)
    ad = adapter_parameters(model)
    head = head_parameters(model)
    n_adapter = sum(p.numel() for p in ad)

    def refit():
        f = {k: torch.from_numpy(features(model, v, cfg.img_size)).to(device) for k, v in splits.items()}
        if cfg.probe_l2 == "harness":   # Caleb's head for the refit (harness_head.py)
            from .harness_head import select_harness
            return select_harness(f["train"], train.y, f["val"], val.y, f["test"], test.y, n_classes)
        return select_logreg(f["train"], train.y, f["val"], val.y, f["test"], test.y, n_classes)

    out = {"n_adapter_params": n_adapter, "schedule": cfg.schedule, "frozen_steps": cfg.frozen_steps}
    if cfg.schedule == "joint":
        out["loss_curve"] = _train_steps(model, ad + head, cfg.frozen_steps, cfg.lr, train, cfg, augment, resize)
        from .train import evaluate
        out["joint_head_val_acc"] = evaluate(model, val, cfg.img_size)
        out["joint_head_test_acc"] = evaluate(model, test, cfg.img_size)
    elif cfg.schedule in ("alternating", "alternating10", "alternating-cont"):
        # alternating: 5 rounds, each a fresh optimizer with its own warmup and cosine (as overnight);
        # alternating10: 10 rounds; alternating-cont: 5 rounds sharing one optimizer and one schedule
        rounds = 10 if cfg.schedule == "alternating10" else 5
        per = cfg.frozen_steps // rounds
        shared = None
        if cfg.schedule == "alternating-cont" and ad:
            opt = torch.optim.AdamW(ad, lr=cfg.lr, weight_decay=cfg.weight_decay)
            total, warm = per * rounds, max(1, round(cfg.lr_warmup_frac * per * rounds))
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
            shared = (opt, sched)
        curve = []
        for r in range(rounds):
            fit = refit()
            set_head_from_logreg(model, fit)
            curve.append({"round": r, "val_acc": fit["val_acc"]})
            _train_steps(model, ad, per, cfg.lr, train, cfg, augment, resize, shared=shared)
        out["rounds"] = curve
    else:
        raise ValueError(cfg.schedule)
    fit = refit()
    out.update({"val_acc": fit["val_acc"], "test_acc": fit["test_acc"], "l2": fit["l2"], **({"C": fit["C"]} if "C" in fit else {}),
                "train_time_s": time.time() - t0})
    return out


# ----------------------------------------------------------------------------
# label-free calibration of the adapter
# ----------------------------------------------------------------------------
def calibrate(cfg, model, original, train_x, rgb, augment, resize) -> dict:
    """Train only the adapter, without labels, so that first-layer outputs on all bands match the
    untouched RGB layer on R, G, B: per-channel mean and log standard deviation ("stats"), or the
    outputs themselves ("distill")."""
    stem = first_layer_module(model)
    params = adapter_parameters(model)
    if not params:
        return {"calib_skipped": "no trainable adapter parameters"}
    rgb = list(rgb)
    original = original.to(train_x.device).eval()
    for p in original.parameters():
        p.requires_grad_(False)

    def loss_fn(x, idx):
        a = stem(x).float()
        with torch.no_grad():
            r = original(x[:, rgb]).float()
        if cfg.calib_mode == "stats":
            d = (0, 2, 3)
            return ((a.mean(d) - r.mean(d)) ** 2 / r.var(d).clamp_min(1e-8)).mean() + \
                ((torch.log(a.std(d).clamp_min(1e-6)) - torch.log(r.std(d).clamp_min(1e-6))) ** 2).mean()
        if cfg.calib_mode == "distill":
            return ((a - r) ** 2).mean() / r.var().clamp_min(1e-8)
        raise ValueError(cfg.calib_mode)

    from .data import Split
    split = Split(train_x, torch.zeros(len(train_x), dtype=torch.long, device=train_x.device))
    losses = _train_steps(model, params, cfg.calib_steps, cfg.calib_lr, split, cfg, augment, resize,
                          loss_fn=loss_fn, weight_decay=0.0)
    for p in model.parameters():          # the run's own mode decides what trains next
        p.requires_grad_(True)
    return {"calib_loss_curve": losses}


# ----------------------------------------------------------------------------
# partial tuning
# ----------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + (x @ self.a.T.to(x.dtype)) @ self.b.T.to(x.dtype)


def inject_lora(model, rank: int) -> list:
    if not hasattr(model, "blocks"):
        raise ValueError("LoRA is implemented for ViTs only")
    params = []
    for blk in model.blocks:
        for name in ("qkv", "proj"):
            lora = LoRALinear(getattr(blk.attn, name), rank)
            setattr(blk.attn, name, lora)
            params += [lora.a, lora.b]
    return params


def partial_modules(model, mode: str) -> list:
    """Modules (besides the first layer and the head) that train in a partial mode."""
    if mode == "normtune":
        return [m for m in model.modules() if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm))]
    if mode == "stage1tune":
        if hasattr(model, "layer1"):                 # ResNet: stem BatchNorm + first stage
            return [model.bn1, model.layer1]
        return [model.blocks[0]]                     # ViT: first block (tokens added in partial_parameters)
    if mode.startswith("lora"):
        return [m for m in model.modules() if isinstance(m, LoRALinear)]
    raise ValueError(mode)


def partial_parameters(model, mode: str) -> list:
    from .adapters import first_layer_parameters
    params = list(first_layer_parameters(model)) + list(head_parameters(model))
    if mode.startswith("lora"):
        params += [p for m in partial_modules(model, mode) for p in (m.a, m.b)]
    else:
        params += [p for m in partial_modules(model, mode) for p in m.parameters()]
    if mode == "stage1tune" and hasattr(model, "pos_embed"):
        params += [model.pos_embed, model.cls_token]
    seen, out = set(), []
    for p in params:
        if id(p) not in seen:
            seen.add(id(p))
            out.append(p)
    return out


def set_partial_train_mode(model, mode: str) -> None:
    """Frozen parts stay in eval mode (fixed BatchNorm statistics); trained norm layers and the
    trained first stage run in train mode."""
    model.eval()
    if mode in PARTIAL_MODES:
        for m in partial_modules(model, mode):
            m.train()


@torch.no_grad()
def reestimate_bn(model, train, img_size: int, augment, resize, batches: int = 50, batch_size: int = 256) -> int:
    """Reset every BatchNorm and re-estimate its running statistics on adapted training images."""
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        raise ValueError("bnstat needs a network with BatchNorm")
    for m in bns:
        m.reset_running_stats()
        m.momentum = None           # cumulative average over the batches seen
    model.eval()
    for m in bns:
        m.train()
    n = len(train.y)
    for _ in range(batches):
        idx = torch.randint(0, n, (min(batch_size, n),), device=train.x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(resize(augment(train.x[idx]), img_size))
    model.eval()
    return len(bns)
