#!/usr/bin/env python
"""Figures and quoted numbers for the second version of the post (the decision-guide rewrite). Never trains.

    python experiments/make_post_v2.py

Reads results/round3_runs.csv (one row per run, every round so far, role == "result" rows only) and, for the
ConvNeXt-T / DINOv2 runs that are not in that file, results/G3-*-timm and results/G3b-* (same rules as
make_rgb_strength_plot.py). Differences are paired by seed and reported as mean with a 95% t-interval.

Outputs in posts/channel-adapters/: fig_band_order, fig_frozen_gap, fig_labels, fig_rgb_strength, fig_ssl, fig_untrained
(each with a _dark variant) and numbers_v2.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
POST = ROOT / "posts" / "channel-adapters"
RN, VIT = "resnet50.a1_in1k", "vit_small_patch16_224.augreg_in21k"
CNX, DINO = "convnext_tiny.fb_in1k", "vit_small_patch14_dinov2.lvd142m"
NAME = {RN: "ResNet-50", VIT: "ViT-S/16", CNX: "ConvNeXt-T", DINO: "DINOv2 ViT-S/14"}
BUDGETS = [0.01, 0.1, 1.0]
NUM: dict[str, float] = {}

D = pd.read_csv(RESULTS / "round3_runs.csv")
D = D[D.role == "result"]
D["lf_steps"] = D.lf_steps.fillna(0)


def runs(dataset="sbd", regime="finetune", method="timm-repeat", model=RN, budget=1.0, exp=None):
    x = D[(D.dataset == dataset) & (D.regime == regime) & (D.method == method) & (D.model == model)
          & np.isclose(D.budget, budget) & (D.band_order == "native")]
    if exp is not None:
        x = x[x.exp == exp]
    return x.groupby("seed").test.mean()


def paired(a: pd.Series, b: pd.Series):
    s = sorted(set(a.index) & set(b.index))
    d = np.array([a[i] - b[i] for i in s])
    if len(d) < 2:
        return float(d.mean()) if len(d) else np.nan, np.nan, len(d)
    return float(d.mean()), float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))), len(d)


def put(key, value):
    NUM[key] = round(float(value), 1)


def put_diff(key, a, b):
    mu, ci, n = paired(a, b)
    put(key, mu)
    if not np.isnan(ci):
        put(key + "_lo", mu - ci)
        put(key + "_hi", mu + ci)
    NUM[key + "_n"] = n
    return mu, ci


# ----------------------------------------------------------------------------------------------- numbers
def numbers():
    for m in (RN, VIT):
        k = NAME[m]
        for b in BUDGETS:
            kb = f"{k}_b{b:g}"
            # the ladder: no training, first layer + head on a frozen network, everything
            put(f"probe_timm_{kb}", runs(regime="frozen-none", model=m, budget=b, exp="R1-base-p").mean())
            for reg, tag in (("frozen-adapter", "fa"), ("finetune", "ft")):
                for meth, mt in (("timm-repeat", "timm"), ("spectral-whiten", "sw"), ("rgb-only", "rgb"),
                                 ("split-stem", "split"), ("rgb-exact-tiled", "exact"), ("pseudo-rgb", "pseudo"),
                                 ("random-init", "random"), ("warmup", "warmup"), ("stem-lr10", "lr10"),
                                 ("wavelength-init", "wave")):
                    r = runs(regime=reg, method=meth, model=m, budget=b)
                    if len(r):
                        put(f"{tag}_{mt}_{kb}", r.mean())
                        if mt != "timm":
                            put_diff(f"{tag}_{mt}_vs_timm_{kb}", r, runs(regime=reg, model=m, budget=b))
            put(f"ft_minus_fa_sw_{kb}", NUM[f"ft_sw_{kb}"] - NUM[f"fa_sw_{kb}"])
            # targeted adaptation (first layer only, residual bands) against fine-tuning with timm's default
            put_diff(f"fa_sw_vs_ft_timm_{kb}", runs(regime="frozen-adapter", method="spectral-whiten", model=m, budget=b),
                     runs(model=m, budget=b))
            # label-free phase (reconstruct hidden bands) on the whole network, then the same evaluations
            sw_probe = runs(regime="frozen-none", method="spectral-whiten", model=m, budget=b)
            for steps in (2000, 10000):
                lf = f"spectral-whiten +LF bandpred {steps}"
                put(f"lf{steps}_probe_{kb}", runs(regime="frozen-none", method=lf, model=m, budget=b).mean())
                put(f"lf{steps}_probe_gain_{kb}",
                    NUM[f"lf{steps}_probe_{kb}"] - sw_probe.mean())
                for reg, tag in (("finetune", "ft"), ("frozen-adapter", "fa")):
                    put_diff(f"lf{steps}_{tag}_vs_sw_{kb}", runs(regime=reg, method=lf, model=m, budget=b),
                             runs(regime=reg, method="spectral-whiten", model=m, budget=b))
                put(f"lf{steps}_ft_{kb}", runs(method=lf, model=m, budget=b).mean())
            put_diff(f"lfrgb_ft_vs_sw_{kb}", runs(method="spectral-whiten +LF bandpred 2000 RGB-only", model=m, budget=b),
                     runs(method="spectral-whiten", model=m, budget=b))
            put_diff(f"extra2000_ft_vs_sw_{kb}", runs(method="spectral-whiten +2000 extra steps", model=m, budget=b),
                     runs(method="spectral-whiten", model=m, budget=b))
        for b in (0.1, 1.0):
            kb = f"{k}_b{b:g}"
            for meth, mt in (("ens-natural+cir+swirc+agri", "ens4"), ("blend-cir", "cir")):
                put(f"probe_{mt}_{kb}", runs(regime="frozen-none", method=meth, model=m, budget=b).mean())
            put(f"probe_ens4_vs_timm_{kb}", NUM[f"probe_ens4_{kb}"] - NUM[f"probe_timm_{kb}"])
            put(f"probe_cir_vs_timm_{kb}", NUM[f"probe_cir_{kb}"] - NUM[f"probe_timm_{kb}"])
            # the transform fitted on another dataset's pixels
            put_diff(f"sw_transfer_ft_vs_sw_{kb}", runs(method="spectral-whiten (transform fitted on eurosat)", model=m, budget=b),
                     runs(method="spectral-whiten", model=m, budget=b))
        # EuroSAT, where the extra bands add little
        for meth, mt in (("timm-repeat", "timm"), ("rgb-only", "rgb"), ("ens-natural+cir+swirc+agri", "ens4")):
            put(f"eurosat_probe_{mt}_{k}", runs("eurosat", "frozen-none", meth, m, 1.0).mean())
        for meth, mt in (("timm-repeat", "timm"), ("rgb-only", "rgb"), ("spectral-whiten", "sw")):
            put(f"eurosat_ft_{mt}_{k}", runs("eurosat", "finetune", meth, m, 1.0).mean())
        # So2Sat official test set, and DL4GAM glacier segmentation (IoU)
        for b in (0.1, 1.0):
            kb = f"{k}_b{b:g}"
            for reg, tag in (("finetune", "ft"), ("frozen-adapter", "fa")):
                put_diff(f"so2sat_{tag}_sw_vs_timm_{kb}", runs("so2sat-lcz", reg, "spectral-whiten", m, b),
                         runs("so2sat-lcz", reg, "timm-repeat", m, b))
            for steps in (2000, 10000):
                lf = f"spectral-whiten +LF bandpred {steps}"
                put_diff(f"so2sat_lf{steps}_ft_vs_sw_{kb}", runs("so2sat-lcz", "finetune", lf, m, b),
                         runs("so2sat-lcz", "finetune", "spectral-whiten", m, b))
        dl = D[(D.dataset == "dl4gam") & (D.model == m) & (D.regime == "finetune")]
        for meth, mt in (("timm-repeat", "timm"), ("spectral-whiten", "sw"), ("rgb-only", "rgb"), ("split-stem", "split")):
            r = dl[dl.method == meth].groupby("seed").test.mean()
            if len(r):
                put(f"dl4gam_ft_{mt}_{k}", r.mean())
    # what makes residual bands work (10% labels, fine-tuned), and composites once training is allowed
    for m in (RN, VIT):
        kb = f"{NAME[m]}_b0.1"
        for meth, mt in (("spectral-whiten-rev", "rev"), ("spectral-whiten-rand0", "rand0"),
                         ("spectral-whiten-rand1", "rand1"), ("spectral-residual-unit", "unit"),
                         ("mv-concat-learned", "mv")):
            put_diff(f"ft_{mt}_vs_sw_{kb}", runs(method=meth, model=m, budget=0.1),
                     runs(method="spectral-whiten", model=m, budget=0.1))
    # untrained probes in the overnight runs: 31 band orders, and the natural composite fed twice
    o = pd.read_csv(RESULTS / "overnight_runs.csv")
    o = o[(o.role == "result") & (o.dataset == "sbd") & (o.budget == 1.0)]
    for m in (RN, VIT):
        k = NAME[m]
        x = o[(o.exp == "O-A1") & (o.model == m)]
        put(f"order_min_{k}", x.test_acc.min()); put(f"order_max_{k}", x.test_acc.max())
        NUM[f"order_n_{k}"] = int(x.band_order.nunique())
        put(f"probe_natural2_{k}", o[(o.exp == "O-B2") & (o.model == m) & (o.adapter == "ens-natural+natural")].test_acc.mean())
    for m in (CNX, DINO):
        put(f"probe_ens4_{NAME[m]}_b1", runs(regime="frozen-none", method="ens-natural+cir+swirc+agri", model=m, budget=1.0).mean())
        put(f"probe_timm_{NAME[m]}_b1", runs(regime="frozen-none", model=m, budget=1.0).mean())
    for m in (CNX, DINO):
        for b in (0.1, 1.0):
            kb = f"{NAME[m]}_b{b:g}"
            for reg, tag in (("finetune", "ft"), ("frozen-adapter", "fa")):
                put_diff(f"{tag}_sw_vs_timm_{kb}", runs(regime=reg, method="spectral-whiten", model=m, budget=b),
                         runs(regime=reg, model=m, budget=b))


# ----------------------------------------------------------------------------------------------- RGB strength
def rgb_strength():
    """rgb-exact-tiled minus timm-repeat (fine-tuned), and first-update alignment with plain RGB (GS)."""
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    from run import lr_parent  # noqa: E402
    lr = json.loads((RESULTS / "lr_choice.json").read_text())
    acc: dict = {}
    for exp in ("E2", "E7"):
        for f in (RESULTS / exp).glob("sbd_*.json"):
            r = json.loads(f.read_text()); c = r["config"]
            if c["adapter"] not in ("timm-repeat", "rgb-exact-tiled") or c.get("mode") != "finetune":
                continue
            if (c["budget"] < 1.0 and "lr_warmup_steps" not in r) or c.get("band_order", "native") != "native":
                continue
            if abs(c["lr"] - lr[c["model"]][lr_parent(c["adapter"])]) > 1e-12:
                continue
            acc.setdefault((c["model"], c["adapter"], c["budget"]), {})[c["seed"]] = 100 * r["test_acc"]
    for exp in ("G3-cnx-timm", "G3-dino-timm", "G3b-cnx", "G3b-dino"):
        for f in (RESULTS / exp).glob("sbd_*.json"):
            r = json.loads(f.read_text()); c = r["config"]
            acc.setdefault((c["model"], c["adapter"], c["budget"]), {})[c["seed"]] = 100 * r["test_acc"]
    out = {}
    for m in (RN, CNX, VIT, DINO):
        for b in BUDGETS:
            a = pd.Series(acc.get((m, "rgb-exact-tiled", b), {}))
            t = pd.Series(acc.get((m, "timm-repeat", b), {}))
            if len(a) and len(t):
                out[(m, b)] = put_diff(f"unscaled_gain_{NAME[m]}_b{b:g}", a, t) + (NUM[f"unscaled_gain_{NAME[m]}_b{b:g}_n"],)

    # is it the size of the first layer's output? G2-ft (3 seeds, same seeds and learning rates for all inputs):
    # timm's tiling rescaled per output channel to the RGB layer's activation statistics, vs RGB filters at full strength
    g2: dict = {}
    for f in (RESULTS / "G2-ft").glob("sbd_*.json"):
        r = json.loads(f.read_text()); c = r["config"]
        g2.setdefault((c["model"], c["adapter"], c["budget"]), {})[c["seed"]] = 100 * r["test_acc"]
    for m in (RN, VIT):
        for b in (0.1, 1.0):
            t = pd.Series(g2[(m, "timm-repeat", b)])
            for a, tag in (("act-matched-timm", "magnitude"), ("rgb-exact-tiled", "fullrgb")):
                put_diff(f"g2_{tag}_vs_timm_{NAME[m]}_b{b:g}", pd.Series(g2[(m, a, b)]), t)

    def is_block(layer):
        return re.match(r"(layer\d+\.\d+|blocks\.\d+|stages\.\d+\.(blocks\.\d+|downsample))$", layer) is not None
    cos: dict = {}
    for f in (RESULTS / "GS").glob("*.json"):
        r = json.loads(f.read_text())
        for a in ("timm-repeat", "rgb-exact-tiled", "spectral-whiten", "spectral-whiten-rgb3n"):
            if a in r["inputs"]:
                v = [x["cos_to_rgb"] for k, x in r["inputs"][a]["grad"]["probe"]["layers"].items()
                     if is_block(k) and "cos_to_rgb" in x]
                cos.setdefault((r["model"], a), []).append(np.mean(v))
    for (m, a), v in cos.items():
        if m in NAME:
            put(f"align_{NAME[m]}_{a}", np.mean(v) * 100)   # in hundredths, so the check sees one decimal
            NUM[f"align_{NAME[m]}_{a}_raw"] = round(float(np.mean(v)), 2)
    return out


# ----------------------------------------------------------------------------------------------- figures
COL = {False: {"probe": "#8a8984", "fa": "#2a78d6", "ft": "#eb6834"},
       True: {"probe": "#9a9992", "fa": "#3987e5", "ft": "#d95926"}}
MCOL = {False: {RN: "#2a78d6", CNX: "#1baf7a", VIT: "#eb6834", DINO: "#4a3aa7"},
        True: {RN: "#3987e5", CNX: "#199e70", VIT: "#d95926", DINO: "#8b7fe0"}}


def theme(dark):
    plt.rcParams.update({
        "figure.facecolor": "#1a1a19" if dark else "white", "axes.facecolor": "#1a1a19" if dark else "white",
        "axes.edgecolor": "#c3c2b7" if dark else "#52514e", "axes.labelcolor": "#ffffff" if dark else "#0b0b0b",
        "xtick.color": "#c3c2b7" if dark else "#52514e", "ytick.color": "#c3c2b7" if dark else "#52514e",
        "text.color": "#ffffff" if dark else "#0b0b0b", "grid.color": "#3a3a38" if dark else "#e6e4df",
        "axes.grid": True, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name, dark):
    fig.savefig(POST / f"{name}{'_dark' if dark else ''}.png", dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def fig_rgb_strength(gains, dark):
    theme(dark)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    models = (RN, CNX, VIT, DINO)
    for i, b in enumerate(BUDGETS):
        for j, m in enumerate(models):
            if (m, b) not in gains:
                continue
            mu, ci, n = gains[(m, b)]
            xx = i + (j - 1.5) * 0.15
            ax.errorbar(xx, mu, yerr=ci, fmt="o", color=MCOL[dark][m], ms=6, capsize=3, lw=1.8,
                        label=NAME[m] if i == 0 else None)
    ax.axhline(0, color=plt.rcParams["axes.edgecolor"], lw=1)
    ax.set_xticks(range(3), ["1% of labels", "10% of labels", "100% of labels"])
    ax.xaxis.grid(False)
    ax.set_ylabel("accuracy gain from not shrinking\nthe RGB filters (points)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_rgb_strength", dark)


def story_numbers():
    """Extra numbers the story figures need (100% labels unless stated)."""
    o = pd.read_csv(RESULTS / "overnight_runs.csv")
    o = o[(o.role == "result") & (o.dataset == "sbd")]
    order = {}
    for m in (RN, VIT):
        k = NAME[m]
        # band order: frozen probe over 31 orders (O-A1), fine-tuned over 5 orders x 5 seeds (E0)
        x = o[(o.exp == "O-A1") & (o.model == m) & (o.budget == 1.0)].set_index("band_order").test_acc
        fz = x - x["native"]
        ft = {}
        for f in (RESULTS / "E0").glob("sbd_*.json"):
            r = json.loads(f.read_text()); c = r["config"]
            if c["model"] == m:
                ft.setdefault(c["band_order"], []).append(100 * r["test_acc"])
        ft = pd.Series({k2: np.mean(v) for k2, v in ft.items()})
        ft = ft - ft["native"]
        order[m] = (fz, ft)
        put(f"order_frozen_range_{k}", fz.max() - fz.min())
        put(f"order_ft_range_{k}", ft.max() - ft.min())
        # untrained options: one probe each, all labels
        for meth, mt, exp in (("rgb-only", "rgb", "R1-base-p"), ("blend-pcaw", "pcaw", "O-B1"), ("blend-cir", "cir", "O-B1")):
            put(f"probe_{mt}_{k}_b1", runs(regime="frozen-none", method=meth, model=m, budget=1.0, exp=exp).mean())
        put(f"probe_pcaw_vs_timm_{k}_b1", NUM[f"probe_pcaw_{k}_b1"] - NUM[f"probe_timm_{k}_b1"])
        for b in BUDGETS:
            put(f"probe_sw_{k}_b{b:g}", runs(regime="frozen-none", method="spectral-whiten", model=m, budget=b).mean())
    for m in (CNX, DINO):
        for reg, tag in (("frozen-adapter", "fa"), ("finetune", "ft")):
            for meth, mt in (("spectral-whiten", "sw"), ("timm-repeat", "timm")):
                put(f"{tag}_{mt}_{NAME[m]}_b1", runs(regime=reg, method=meth, model=m, budget=1.0).mean())
    for m in (RN, VIT, CNX, DINO):   # what training the first layer, or everything, adds to a frozen timm model
        k = NAME[m]
        put(f"gain_fa_over_probe_timm_{k}_b1", NUM[f"fa_timm_{k}_b1"] - NUM[f"probe_timm_{k}_b1"])
        put(f"gain_ft_over_probe_timm_{k}_b1", NUM[f"ft_timm_{k}_b1"] - NUM[f"probe_timm_{k}_b1"])
    return order


def _bars_label(ax, xs, ys, fmt="{:.1f}"):
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.8, fmt.format(y), ha="center", va="bottom", fontsize=8.5)


def fig_band_order(order, dark):
    theme(dark)
    c = COL[dark]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, (RN, VIT)):
        fz, ft = order[m]
        for x, (s_, col) in enumerate(((fz, c["probe"]), (ft, c["ft"]))):
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(s_)), s_.values, s=22, color=col, alpha=0.85, zorder=3)
            ax.plot([x - 0.28, x + 0.28], [s_.min()] * 2, color=col, lw=1)
            ax.plot([x - 0.28, x + 0.28], [s_.max()] * 2, color=col, lw=1)
        ax.axhline(0, color=plt.rcParams["axes.edgecolor"], lw=1)
        ax.set_xticks([0, 1], ["nothing trained\n(31 band orders)", "fine-tuned\n(5 band orders)"], fontsize=9)
        ax.set_xlim(-0.6, 1.6)
        ax.xaxis.grid(False)
        ax.set_title(NAME[m], loc="left", fontsize=11)
    axes[0].set_ylabel("accuracy minus the dataset's\nown band order (points)")
    fig.tight_layout()
    save(fig, "fig_band_order", dark)


def fig_frozen_gap(dark):
    theme(dark)
    c = COL[dark]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    w = 0.26
    series = (("probe_timm_{k}_b1", c["probe"], "nothing trained"),
              ("fa_timm_{k}_b1", c["fa"], "first layer trained, rest frozen"),
              ("ft_timm_{k}_b1", c["ft"], "everything trained"))
    for i, m in enumerate((RN, VIT, CNX, DINO)):
        for j, (key, col, lab) in enumerate(series):
            y = NUM[key.format(k=NAME[m])]
            ax.bar(i + (j - 1) * w, y, w * 0.92, color=col, label=lab if i == 0 else None, zorder=3)
            _bars_label(ax, [i + (j - 1) * w], [y])
    ax.set_xticks(range(4), [NAME[m] for m in (RN, VIT, CNX, DINO)])
    ax.xaxis.grid(False)
    ax.set_ylim(40, 95)
    ax.set_ylabel("test accuracy (%)")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), fontsize=9)
    fig.tight_layout()
    save(fig, "fig_frozen_gap", dark)


def fig_labels(dark):
    theme(dark)
    c = COL[dark]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    x = np.array([1, 10, 100])
    series = (("ft_sw_{k}_b{b:g}", c["ft"], "-", "everything trained"),
              ("fa_sw_{k}_b{b:g}", c["fa"], "-", "first layer trained, rest frozen"),
              ("ft_timm_{k}_b{b:g}", c["ft"], "--", "everything trained, with timm's default first layer"))
    for ax, m in zip(axes, (RN, VIT)):
        k = NAME[m]
        for key, col, ls, lab in series:
            y = [NUM[key.format(k=k, b=b)] for b in BUDGETS]
            ax.plot(x, y, color=col, ls=ls, marker="o", ms=5, mew=1.8,
                    mfc=col if ls == "-" else plt.rcParams["axes.facecolor"], label=lab)
        for b, xx, side in ((1.0, 100, 1.12), (0.01, 1, 0.88)):
            hi, lo = NUM[f"ft_sw_{k}_b{b:g}"], NUM[f"fa_sw_{k}_b{b:g}"]
            ax.plot([xx * side] * 2, [lo, hi], color=plt.rcParams["text.color"], lw=1)
            ax.text(xx * side * (1.05 if side > 1 else 0.95), (hi + lo) / 2, f"{hi - lo:.1f}", fontsize=8.5,
                    va="center", ha="left" if side > 1 else "right")
        ax.set_xlim(0.6, 170)
        ax.set_xscale("log"); ax.set_xticks(x, ["1%", "10%", "100%"]); ax.minorticks_off()
        ax.set_xlabel("labelled training images used")
        ax.set_title(k, loc="left", fontsize=11)
    axes[0].set_ylabel("test accuracy (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig_labels", dark)


def fig_ssl(dark):
    theme(dark)
    c = COL[dark]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    x = np.array([1, 10, 100])
    series = (("ft_sw_{k}_b{b:g}", c["ft"], "--", "fine-tuned"),
              ("lf2000_ft_{k}_b{b:g}", c["ft"], "-", "fine-tuned, after self-supervised pretraining"),
              ("probe_sw_{k}_b{b:g}", c["probe"], "--", "frozen, nothing trained"),
              ("lf2000_probe_{k}_b{b:g}", c["probe"], "-", "frozen, nothing trained, after self-supervised pretraining"))
    for ax, m in zip(axes, (RN, VIT)):
        k = NAME[m]
        for key, col, ls, lab in series:
            y = [NUM[key.format(k=k, b=b)] for b in BUDGETS]
            ax.plot(x, y, color=col, ls=ls, marker="o", ms=5, mew=1.8,
                    mfc=col if ls == "-" else plt.rcParams["axes.facecolor"], label=lab)
        ax.set_xscale("log"); ax.set_xticks(x, ["1%", "10%", "100%"]); ax.minorticks_off()
        ax.set_xlabel("labelled training images used")
        ax.set_title(k, loc="left", fontsize=11)
    axes[0].set_ylabel("test accuracy (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.1), fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig_ssl", dark)


def fig_untrained(dark):
    theme(dark)
    c = COL[dark]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    rows = (("probe_rgb_{k}_b1", "RGB only"), ("probe_timm_{k}_b1", "timm's default"),
            ("probe_pcaw_{k}_b1", "PCA of all bands to 3 channels"), ("probe_cir_{k}_b1", "colour-infrared (NIR, red, green)"),
            ("probe_ens4_{k}_b1", "four composites, embeddings concatenated"))
    for ax, m in zip(axes, (RN, VIT)):
        k = NAME[m]
        ys = [NUM[key.format(k=k)] for key, _ in rows]
        cols = [c["probe"]] * 4 + [c["fa"]]
        ax.barh(range(len(rows)), ys, color=cols, height=0.65, zorder=3)
        for i, y in enumerate(ys):
            ax.text(y + 0.4, i, f"{y:.1f}", va="center", fontsize=8.5)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows] if m == RN else [""] * len(rows), fontsize=9)
        ax.set_xlim(50, 78)
        ax.yaxis.grid(False)
        ax.set_title(k, loc="left", fontsize=11)
        ax.set_xlabel("test accuracy (%), frozen network")
    fig.tight_layout()
    save(fig, "fig_untrained", dark)


def main():
    numbers()
    gains = rgb_strength()
    order = story_numbers()
    for dark in (False, True):
        fig_band_order(order, dark)
        fig_frozen_gap(dark)
        fig_labels(dark)
        fig_rgb_strength(gains, dark)
        fig_ssl(dark)
        fig_untrained(dark)
    (POST / "numbers_v2.json").write_text(json.dumps(dict(sorted(NUM.items())), indent=1))
    print(len(NUM), "numbers")


if __name__ == "__main__":
    main()
