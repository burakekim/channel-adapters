"""One experimental run: a full fine-tune or a linear probe.

The whole dataset lives on the GPU as a float tensor; batches are indexed,
augmented (flips, 90-degree rotations), bilinearly resized to ``img_size`` and
fed to the model. A run writes one JSON file with its configuration, the
per-epoch validation curve, the final test accuracy and timing.
"""

from __future__ import annotations

import copy
import json
import os
import math
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import FIRST_LAYER_LR_MULT, adapt_model, first_layer_parameters
from .data import DN_OFFSET, Dataset, Split, band_order, band_stats, load_dataset, subsample
from .models import build_model, first_layer_module, head_parameters
from . import overnight
from . import harness_head

LR_GRID = (1e-4, 3e-4, 1e-3, 3e-3)
# 100 / 10 / 1% are the repository's; 50 / 20 / 5 / 2% are Caleb's (finetune_fractions), so tables merge across the two studies
EPOCHS_FOR_BUDGET = {1.0: 20, 0.5: 32, 0.2: 62, 0.1: 100, 0.05: 123, 0.02: 162, 0.01: 200}


@dataclass
class RunConfig:
    dataset: str = "sbd"
    model: str = "resnet50.a1_in1k"
    adapter: str = "timm-repeat"
    band_order: str = "native"          # key of data.band_orders
    budget: float = 1.0
    seed: int = 0
    lr: float = 1e-3
    mode: str = "finetune"              # "finetune", "stemtune" (backbone frozen: first layer + head) or "probe"
    epochs: int | None = None
    stage1_frac: float = 0.15           # adapter == "warmup": fraction of steps training only the first layer + head
    img_size: int = 128
    batch_size: int = 256
    weight_decay: float = 0.05
    lr_warmup_frac: float = 0.05        # linear learning-rate warmup, as a fraction of all steps
    band_dropout: float = 0.0           # training only: each non-RGB band of each image is set to its mean with this probability
    probe_budgets: tuple[float, ...] = (1.0, 0.1, 0.01)
    probe_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    probe_l2: str = "coarse"            # "coarse" (5 penalties, as before), "fine" (15, 1e-6 to 10), "caleb" (his 40 values
                                        # of C on our standardised head) or "harness" (geo-eval-harness head exactly: harness_head.py)
    frozen_steps: int = 485             # mode "frozen": adapter steps (5 epochs of Similar-but-Different at 100%)
    schedule: str = "joint"             # mode "frozen": "joint" or "alternating"
    calib_mode: str = ""                # label-free adapter calibration before training: "stats" or "distill"
    calib_steps: int = 300
    calib_lr: float = 1e-3
    lf_obj: str = ""                    # label-free phase on the whole network before the mode (labelfree.py)
    lf_steps: int = 2000
    lf_lr: float = 1e-4
    lf_rgb_only: bool = False           # hide the non-RGB bands during the label-free phase (control)
    lf_pool: str = "train"              # unlabeled images for the phase: the training split, or a larger pool
    extra_steps: int = 0                # finetune: extra supervised steps (compute-matched control)
    calib_source: str = ""              # fit data-dependent transforms (spectral-whiten) on another dataset's pixels
    exp: str = "dev"
    tag: str = ""

    def run_id(self) -> str:
        parts = [self.dataset, self.model.split(".")[0], self.adapter, self.band_order,
                 f"b{self.budget:g}", f"s{self.seed}", f"lr{self.lr:g}", self.mode]
        if self.band_dropout:
            parts.append(f"bd{self.band_dropout:g}")
        if self.mode == "frozen":
            parts.append(f"{self.schedule}{self.frozen_steps}")
        if self.calib_mode:
            parts.append(f"cal-{self.calib_mode}{self.calib_steps}")
        if self.probe_l2 != "coarse" and self.mode in ("probe", "bnstat", "lfonly", "frozen"):
            parts.append(f"l2{self.probe_l2}")
        if self.lf_obj:
            parts.append(f"lf-{self.lf_obj}{self.lf_steps}-{self.lf_lr:g}" + ("-rgbonly" if self.lf_rgb_only else "")
                         + (f"-{self.lf_pool}" if self.lf_pool != "train" else ""))
        if self.extra_steps:
            parts.append(f"xs{self.extra_steps}")
        if self.calib_source:
            parts.append(f"fit-{self.calib_source}")
        if self.tag:
            parts.append(self.tag)
        return "_".join(parts)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# data on device
# ----------------------------------------------------------------------------
def prepare(ds: Dataset, order: list[int], device) -> tuple[dict[str, Split], list[int], dict]:
    """Reorder bands, z-score with train statistics, move to ``device``.

    Also returns the per-band statistics used, for the options that need physical units back.
    """
    mean, std = band_stats(ds.train)
    mean, std = mean[order], std[order].clamp_min(1e-6)
    out = {}
    for name in ("train", "val", "test"):
        s = getattr(ds, name)
        x = (s.x[:, order].float() - mean[None, :, None, None]) / std[None, :, None, None]
        out[name] = Split(x.to(device), s.y.to(device))
    rgb = [order.index(i) for i in ds.rgb_indices]  # positions of R,G,B in the new order
    return out, rgb, {"mean": mean, "std": std, "offset": DN_OFFSET[ds.name]}


def calibration(train: Split, stats: dict, img_size: int, n: int = 2048, seed: int = 0) -> dict:
    """Unlabeled training images for the options that look at data before training (all of the
    training split, whatever the label budget: only the labels are scarce)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(train.y), generator=g)[:n]
    return {"x": train.x[idx.to(train.x.device)].float().cpu(), "img_size": img_size, **stats}


def augment(x: torch.Tensor) -> torch.Tensor:
    if torch.rand(()) < 0.5:
        x = x.flip(-1)
    if torch.rand(()) < 0.5:
        x = x.flip(-2)
    k = int(torch.randint(0, 4, ()))
    return torch.rot90(x, k, dims=(-2, -1)) if k else x


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(model, split: Split, img_size: int, batch_size: int = 512) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(split.y), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(resize(split.x[i:i + batch_size], img_size))
        correct += (logits.argmax(1) == split.y[i:i + batch_size]).sum().item()
    return correct / len(split.y)


@torch.no_grad()
def features(model, split: Split, img_size: int, batch_size: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(split.y), batch_size):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.forward_head(model.forward_features(resize(split.x[i:i + batch_size], img_size)), pre_logits=True)
        out.append(f.float().cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------------
# fine-tune
# ----------------------------------------------------------------------------
def set_trainable(model, params_on) -> None:
    on = {id(p) for p in params_on}
    for p in model.parameters():
        p.requires_grad_(id(p) in on)


def band_dropout(x: torch.Tensor, rgb, p: float) -> torch.Tensor:
    """Set each non-RGB band of each image to its training mean (0 after z-scoring) with probability p,
    as when a band is cloud-masked or missing."""
    keep = (torch.rand(x.shape[0], x.shape[1], 1, 1, device=x.device) >= p).to(x.dtype)
    keep[:, list(rgb)] = 1
    return x * keep


def finetune(cfg: RunConfig, model, splits, device, rgb=()) -> dict:
    train, val, test = splits["train"], splits["val"], splits["test"]
    n = len(train.y)
    steps_per_epoch = max(1, math.ceil(n / cfg.batch_size))
    epochs = cfg.epochs or EPOCHS_FOR_BUDGET.get(cfg.budget, 20)
    if cfg.extra_steps:
        epochs += math.ceil(cfg.extra_steps / steps_per_epoch)
    total_steps = epochs * steps_per_epoch
    # both warmups are fractions of training, so they mean the same thing at every label budget
    # (at the full budget they equal 1 and 3 epochs exactly: 97 and 291 of 1940 steps)
    warm_steps = max(1, round(cfg.lr_warmup_frac * total_steps))
    stage1_steps = round(cfg.stage1_frac * total_steps) if cfg.adapter == "warmup" else 0

    mult = FIRST_LAYER_LR_MULT.get(cfg.adapter, 1.0)
    if mult != 1.0:
        stem = {id(q) for q in first_layer_parameters(model)}
        groups = [{"params": [q for q in model.parameters() if id(q) in stem], "lr": cfg.lr * mult},
                  {"params": [q for q in model.parameters() if id(q) not in stem], "lr": cfg.lr}]
    else:
        groups = [{"params": list(model.parameters()), "lr": cfg.lr}]
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm_steps if s < warm_steps
        else 0.5 * (1 + math.cos(math.pi * (s - warm_steps) / max(1, total_steps - warm_steps))))

    stage1 = cfg.adapter == "warmup"
    stem_only = cfg.mode == "stemtune"
    partial = overnight.is_partial(cfg.mode)
    if stage1 or stem_only:
        set_trainable(model, first_layer_parameters(model) + head_parameters(model))
    if partial:
        set_trainable(model, overnight.partial_parameters(model, cfg.mode))

    curve, step, t0 = [], 0, time.time()
    for epoch in range(epochs):
        # stemtune: the frozen backbone stays in eval mode (BatchNorm statistics fixed); the first
        # layer and the head have no BatchNorm or dropout, so eval mode changes nothing for them
        if partial:
            overnight.set_partial_train_mode(model, cfg.mode)
        else:
            model.train(not stem_only)
        perm = torch.randperm(n, device=device)
        running = 0.0
        for i in range(0, n, cfg.batch_size):
            if stage1 and not stem_only and step >= stage1_steps:
                set_trainable(model, list(model.parameters()))
                stage1 = False
            idx = perm[i:i + cfg.batch_size]
            x = augment(train.x[idx])
            if cfg.band_dropout:
                x = band_dropout(x, rgb, cfg.band_dropout)
            x = resize(x, cfg.img_size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), train.y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            running += loss.item() * len(idx)
        curve.append({"epoch": epoch + 1, "train_loss": running / n,
                      "val_acc": evaluate(model, val, cfg.img_size), "time": time.time() - t0})
    final_val = curve[-1]["val_acc"]
    reach = next((c["epoch"] for c in curve if c["val_acc"] >= 0.95 * final_val), epochs)
    return {
        "val_acc": final_val,
        "best_val_acc": max(c["val_acc"] for c in curve),
        "test_acc": evaluate(model, test, cfg.img_size),
        "epochs": epochs,
        "steps": total_steps,
        "lr_warmup_steps": warm_steps,
        "stage1_steps": stage1_steps,
        "epochs_to_95pct": reach,
        "curve": curve,
        "train_time_s": time.time() - t0,
        "diverged": not math.isfinite(curve[-1]["train_loss"]),
    }


# ----------------------------------------------------------------------------
# linear probe (multinomial logistic regression, full-batch L-BFGS on the GPU)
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


def probe(cfg: RunConfig, model, splits, ds: Dataset, models=None) -> dict:
    """Linear probe. ``models`` (several adapted copies of one network) concatenates their features."""
    t0 = time.time()
    device = splits["train"].x.device
    feats = {k: torch.from_numpy(np.concatenate([features(m, v, cfg.img_size) for m in (models or [model])], 1)).to(device)
             for k, v in splits.items()}
    ys = {k: v.y for k, v in splits.items()}
    n_classes = len(ds.classes)
    results = []
    for budget in cfg.probe_budgets:
        for seed in cfg.probe_seeds:
            sub = subsample(Split(feats["train"], ys["train"]), budget, seed)
            if cfg.probe_l2 == "harness":   # Caleb's head exactly: raw features, C grid, his L-BFGS settings
                fit = harness_head.select_harness(sub.x, sub.y, feats["val"], ys["val"], feats["test"], ys["test"], n_classes)
                results.append({"budget": budget, "seed": seed, "l2": fit["l2"], "C": fit["C"],
                                "val_acc": fit["val_acc"], "test_acc": fit["test_acc"]})
                if budget >= 1.0:
                    break
                continue
            mu, sd = sub.x.mean(0, keepdim=True), sub.x.std(0, keepdim=True).clamp_min(1e-6)
            xtr, xva, xte = ((a - mu) / sd for a in (sub.x, feats["val"], feats["test"]))
            best = None
            if cfg.probe_l2 == "caleb":   # his head: 40 values of C in 1e-6..1e4; our loss is mean CE + l2/2 |w|^2, so l2 = 1/(C n)
                grid = tuple(float(1 / (c * len(sub.y))) for c in np.logspace(-6, 4, 40))
            else:
                grid = overnight.L2_FINE if cfg.probe_l2 == "fine" else (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
            for l2 in grid:   # small l2 = large C
                w, b = fit_logreg(xtr, sub.y, n_classes, l2)
                va = ((xva @ w + b).argmax(1) == ys["val"]).float().mean().item()
                if best is None or va > best[0]:
                    best = (va, l2, ((xte @ w + b).argmax(1) == ys["test"]).float().mean().item())
            results.append({"budget": budget, "seed": seed, "l2": best[1], "val_acc": best[0], "test_acc": best[2]})
            if budget >= 1.0:
                break  # the full budget has no sampling randomness
    return {"probe": results, "feature_dim": int(feats["train"].shape[1]), "train_time_s": time.time() - t0}


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------
def run_labelfree(cfg, ds, model, original, splits, full_train, rgb, device, xdiag) -> dict:
    """Run (mode lfonly) or load (any other mode) the label-free phase for this configuration and seed."""
    from . import labelfree
    path = labelfree.ckpt_path(cfg)
    if cfg.mode != "lfonly":
        if not path.exists():
            raise FileNotFoundError(f"label-free checkpoint missing: {path} (run its lfonly experiment first)")
        model.load_state_dict(torch.load(path, map_location=device))
        return {"lf_ckpt": str(path)}
    pool = full_train.x if cfg.lf_pool == "train" else load_pool(cfg, ds, device)
    teacher = build_model(cfg.model, num_classes=len(ds.classes), img_size=cfg.img_size)
    out = labelfree.labelfree(cfg, model, teacher, pool, rgb, augment, resize)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    out["lf_ckpt"] = str(path)
    out["diag_after_lf"] = overnight.first_layer_diag(model, original, xdiag, rgb)
    # probes at 100% labels: all bands (used to select the phase's learning rate, on validation), RGB through the
    # original first layer (forgetting), and all bands with the non-RGB bands mean-imputed (ignored bands?)
    pc = RunConfig(**{**asdict(cfg), "probe_budgets": (1.0,), "probe_l2": "fine"})
    p_all = probe(pc, model, splits, ds)["probe"][0]
    p_rgb = probe(pc, labelfree.rgb_through_original(model, original, rgb), splits, ds)["probe"][0]
    others = [i for i in range(splits["train"].x.shape[1]) if i not in set(rgb)]
    masked = {k: Split(v.x.clone(), v.y) for k, v in splits.items()}
    for v in masked.values():
        v.x[:, others] = 0
    p_noextra = probe(pc, model, masked, ds)["probe"][0]
    out.update({"val_acc": p_all["val_acc"], "test_acc": p_all["test_acc"],
                "probe_all": p_all, "probe_rgb_original_layer": p_rgb, "probe_extra_mean_imputed": p_noextra,
                "extra_band_sensitivity": labelfree.extra_band_sensitivity(model, splits["val"].x[:512], rgb,
                                                                            cfg.img_size, resize)})
    return out


def load_pool(cfg, ds, device):
    """A larger unlabeled pool for the label-free phase, z-scored with the training split's statistics."""
    from .data import DATA_ROOT
    f = DATA_ROOT / ds.name / f"{cfg.lf_pool}_x.npy"
    if not f.exists():
        raise FileNotFoundError(f"no unlabeled pool {f}")
    mean, std = band_stats(ds.train)
    x = torch.from_numpy(np.load(f).astype(np.float32))
    return ((x - mean[None, :, None, None]) / std.clamp_min(1e-6)[None, :, None, None]).to(device)


def run(cfg: RunConfig, out_dir: Path | str = "results") -> dict:
    t_start = time.time()
    if not torch.cuda.is_available() and not os.environ.get("CHADAPT_ALLOW_CPU"):
        # one overnight sweep run landed on a node without a usable GPU and ran 2.7 hours on the CPU
        raise RuntimeError("no CUDA device; set CHADAPT_ALLOW_CPU=1 to run on the CPU anyway")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    ds = load_dataset(cfg.dataset)
    order = band_order(ds.bands, cfg.band_order)
    bands = [ds.bands[i] for i in order]
    splits, rgb, stats = prepare(ds, order, device)
    full_train = splits["train"]
    seg = cfg.mode.startswith("seg")
    if seg:
        if cfg.budget < 1.0:   # masks as labels: subsample whole patches
            g = torch.Generator().manual_seed(cfg.seed)
            keep = torch.randperm(len(full_train.y), generator=g)[: max(1, round(cfg.budget * len(full_train.y)))]
            splits["train"] = Split(full_train.x[keep.to(full_train.x.device)], full_train.y[keep.to(full_train.y.device)])
    elif cfg.mode not in ("probe", "bnstat"):
        splits["train"] = subsample(splits["train"], cfg.budget, cfg.seed)
    # unlabeled images from the whole training split; labelled ones only from the labelled subset
    calib = calibration(full_train, stats, cfg.img_size)
    if cfg.calib_source:
        # the same unlabeled sample, but from another dataset: its own z-scoring, bands matched by name
        src = load_dataset(cfg.calib_source)
        src_order = [src.bands.index(b) for b in bands]
        src_splits, _, src_stats = prepare(src, src_order, device)
        calib["x"] = calibration(src_splits["train"], src_stats, cfg.img_size)["x"]
        del src_splits
    lab = full_train if seg else subsample(full_train, cfg.budget if cfg.mode not in ("probe", "bnstat") else 1.0, cfg.seed)
    li = torch.randperm(len(lab.y), generator=torch.Generator().manual_seed(0))[:2048]
    calib["labeled_x"], calib["labeled_y"] = lab.x[li.to(lab.x.device)].float().cpu(), lab.y[li.to(lab.y.device)].cpu()

    def make(adapter):
        m = build_model(cfg.model, num_classes=len(ds.classes), img_size=cfg.img_size)
        original = copy.deepcopy(first_layer_module(m))
        if adapter.startswith("mv-"):
            from .adapters_overnight import build_multiview
            return build_multiview(adapter, m, len(order), rgb, bands, len(ds.classes)).to(device), original.to(device)
        adapt_model(m, adapter, n_bands=len(order), rgb=rgb, bands=bands, calib=calib)
        return m.to(device), original.to(device)

    record = {"config": asdict(cfg), "run_id": cfg.run_id(), "git_sha": git_sha(), "bands": bands, "rgb_positions": rgb,
              "n_train": int(len(splits["train"].y)), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    xdiag = resize(splits["val"].x[:64], cfg.img_size)
    if cfg.adapter.startswith("ens-"):
        if cfg.mode != "probe":
            raise ValueError("ensembles are probe-only")
        models = [make(f"blend-{c}")[0] for c in cfg.adapter[len("ens-"):].split("+")]
        record["n_views"] = len(models)
        record.update(probe(cfg, models[0], splits, ds, models=models))
    else:
        model, original = make(cfg.adapter)
        if cfg.mode.startswith("lora"):
            overnight.inject_lora(model, int(cfg.mode[len("lora"):]))
            model.to(device)
        if not cfg.adapter.startswith("mv-"):
            record["diag_init"] = overnight.first_layer_diag(model, original, xdiag, rgb)
        if cfg.lf_obj:
            record.update(run_labelfree(cfg, ds, model, original, splits, full_train, rgb, device, xdiag))
            if cfg.mode == "lfonly":
                record["wall_time_s"] = time.time() - t_start
                out = Path(out_dir) / cfg.exp
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{cfg.run_id()}.json").write_text(json.dumps(record, indent=1))
                return record
        if cfg.calib_mode:
            record.update(overnight.calibrate(cfg, model, original, full_train.x, rgb, augment, resize))
            record["diag_calibrated"] = overnight.first_layer_diag(model, original, xdiag, rgb)
        if seg:
            from .segment import SegModel, train_seg
            segm = SegModel(model, len(order), cfg.img_size).to(device)
            record.update(train_seg(cfg, segm, splits, device))
        elif cfg.mode in ("finetune", "stemtune") or overnight.is_partial(cfg.mode):
            record.update(finetune(cfg, model, splits, device, rgb))
            trainable = (first_layer_parameters(model) + head_parameters(model) if cfg.mode == "stemtune"
                         else overnight.partial_parameters(model, cfg.mode) if overnight.is_partial(cfg.mode)
                         else list(model.parameters()))
            record["n_trainable_params"] = int(sum(p.numel() for p in trainable))
        elif cfg.mode == "probe":
            record.update(probe(cfg, model, splits, ds))
        elif cfg.mode == "bnstat":
            record["n_bn_layers"] = overnight.reestimate_bn(model, full_train, cfg.img_size, augment, resize)
            record.update(probe(cfg, model, splits, ds))
        elif cfg.mode == "frozen":
            record.update(overnight.frozen(cfg, model, splits, ds, features, augment, resize))
            record["n_trainable_params"] = record["n_adapter_params"] + int(sum(p.numel() for p in head_parameters(model)))
        else:
            raise ValueError(cfg.mode)
        if cfg.mode not in ("probe",) and not cfg.adapter.startswith("mv-") and not seg:
            record["diag_final"] = overnight.first_layer_diag(model, original, xdiag, rgb)
    record["wall_time_s"] = time.time() - t_start

    out = Path(out_dir) / cfg.exp
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cfg.run_id()}.json").write_text(json.dumps(record, indent=1))
    return record
