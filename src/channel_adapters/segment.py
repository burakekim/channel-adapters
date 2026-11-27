"""Semantic segmentation with an adapted backbone (round 3, priority 2 stretch: DL4GAM glacier mapping).

segft      everything trains (backbone, input option, decoder).
segfrozen  the backbone is frozen in eval mode; the input option (its adapter parameters) and the decoder train.

Decoder: an FPN-lite on the backbone's intermediate features (ResNet: layer1-4, strides 4-32; ViT: blocks 3, 6,
9, 12, stride 16), each projected to 128 channels by a 1x1 convolution, upsampled to the finest map and summed,
then 3x3 conv + GroupNorm + ReLU and a 1x1 classifier, upsampled to the input. The score is the IoU of the glacier
class over all pixels of a split (``val_acc`` / ``test_acc`` hold validation / test glacier IoU so that the usual
learning-rate selection applies).
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adapters_overnight import adapter_parameters


class SegModel(nn.Module):
    def __init__(self, backbone: nn.Module, n_bands: int, img_size: int, width: int = 128, n_classes: int = 2):
        super().__init__()
        self.backbone = backbone
        self.indices = [2, 5, 8, 11] if hasattr(backbone, "blocks") else [1, 2, 3, 4]
        with torch.no_grad():
            p = next(backbone.parameters())
            feats = self.features(torch.zeros(1, n_bands, img_size, img_size, device=p.device))
        self.lateral = nn.ModuleList([nn.Conv2d(f.shape[1], width, 1) for f in feats])
        self.head = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.ReLU(inplace=True),
                                  nn.Conv2d(width, n_classes, 1))

    def features(self, x):
        kw = {"output_fmt": "NCHW"} if hasattr(self.backbone, "blocks") else {}
        return self.backbone.forward_intermediates(x, indices=self.indices, intermediates_only=True, **kw)

    def forward(self, x):
        feats = self.features(x)
        size = max((f.shape[-2:] for f in feats), key=lambda s: s[0])
        y = sum(F.interpolate(lat(f), size=size, mode="bilinear", align_corners=False) for lat, f in zip(self.lateral, feats))
        return F.interpolate(self.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)

    def decoder_parameters(self):
        return list(self.lateral.parameters()) + list(self.head.parameters())


def seg_augment(x, y):
    if torch.rand(()) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(()) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, ()))
    return (torch.rot90(x, k, dims=(-2, -1)), torch.rot90(y, k, dims=(-2, -1))) if k else (x, y)


@torch.no_grad()
def iou(model, split, batch_size: int = 64) -> dict:
    model.eval()
    inter = union = correct = total = 0
    for i in range(0, len(split.y), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(split.x[i:i + batch_size].float()).argmax(1)
        y = split.y[i:i + batch_size]
        inter += ((pred == 1) & (y == 1)).sum().item()
        union += ((pred == 1) | (y == 1)).sum().item()
        correct += (pred == y).sum().item()
        total += y.numel()
    return {"iou_glacier": inter / max(union, 1), "pixel_acc": correct / total}


def train_seg(cfg, model: SegModel, splits, device) -> dict:
    t0 = time.time()
    train, val, test = splits["train"], splits["val"], splits["test"]
    frozen = cfg.mode == "segfrozen"
    params = (adapter_parameters(model.backbone) + model.decoder_parameters()) if frozen else list(model.parameters())
    on = {id(p) for p in params}
    for p in model.parameters():
        p.requires_grad_(id(p) in on)
    n = len(train.y)
    steps_per_epoch = max(1, math.ceil(n / cfg.batch_size))
    epochs = cfg.epochs or 40
    total = epochs * steps_per_epoch
    warm = max(1, round(cfg.lr_warmup_frac * total))
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    curve = []
    for epoch in range(epochs):
        model.train(not frozen)
        if frozen:
            model.lateral.train()
            model.head.train()
        perm = torch.randperm(n, device=device)
        run = 0.0
        for i in range(0, n, cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            x, y = seg_augment(train.x[idx].float(), train.y[idx])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            curve.append({"epoch": epoch + 1, "train_loss": run / n, "val_iou": iou(model, val)["iou_glacier"]})
    v, t = iou(model, val), iou(model, test)
    return {"val_acc": v["iou_glacier"], "test_acc": t["iou_glacier"], "val_pixel_acc": v["pixel_acc"],
            "test_pixel_acc": t["pixel_acc"], "curve": curve, "epochs": epochs, "steps": total,
            "train_time_s": time.time() - t0, "diverged": not math.isfinite(curve[-1]["train_loss"]),
            "n_trainable_params": int(sum(p.numel() for p in params))}
