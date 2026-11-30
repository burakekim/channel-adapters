#!/usr/bin/env python
"""Figures and quoted numbers for the second version of the post (the decision-guide rewrite). Never trains.

    python experiments/make_post_v2.py

Reads results/round3_runs.csv (one row per run, every round so far, role == "result" rows only) and, for the
ConvNeXt-T / DINOv2 runs that are not in that file, results/G3-*-timm and results/G3b-* (same rules as
make_rgb_strength_plot.py). Differences are paired by seed and reported as mean with a 95% t-interval.

Outputs in posts/channel-adapters/: fig_regimes(_dark).png, fig_rgb_strength(_dark).png, numbers_v2.json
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


def fig_regimes(dark):
    theme(dark)
    c = COL[dark]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    series = [("probe", "timm", "nothing trained, timm's tiling"),
              ("fa", "timm", "first layer trained, timm's tiling"),
              ("fa", "sw", "first layer trained, residual bands"),
              ("ft", "timm", "everything trained, timm's tiling"),
              ("ft", "sw", "everything trained, residual bands")]
    x = np.array([1, 10, 100])
    for ax, m in zip(axes, (RN, VIT)):
        k = NAME[m]
        for reg, meth, label in series:
            key = f"probe_timm_{k}_b{{b:g}}" if reg == "probe" else f"{reg}_{meth}_{k}_b{{b:g}}"
            y = [NUM[key.format(b=b)] for b in BUDGETS]
            ax.plot(x, y, color=c[reg], ls="--" if meth == "timm" else "-", marker="o", ms=5,
                    mfc=c[reg] if meth != "timm" else plt.rcParams["axes.facecolor"], mew=1.8, label=label)
        ax.set_xscale("log")
        ax.set_xticks(x, ["1%", "10%", "100%"])
        ax.minorticks_off()
        ax.set_xlabel("labelled training images used")
        ax.set_title(k, loc="left", fontsize=11)
    axes[0].set_ylabel("test accuracy (%)")
    h, lab = axes[0].get_legend_handles_labels()
    blank = plt.Line2D([], [], ls="none")   # one legend column per level of training
    fig.legend([h[0], blank] + h[1:], [lab[0], ""] + lab[1:], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.12), fontsize=9.5)
    fig.tight_layout()
    save(fig, "fig_regimes", dark)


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


def main():
    numbers()
    gains = rgb_strength()
    for dark in (False, True):
        fig_regimes(dark)
        fig_rgb_strength(gains, dark)
    (POST / "numbers_v2.json").write_text(json.dumps(dict(sorted(NUM.items())), indent=1))
    print(len(NUM), "numbers")


if __name__ == "__main__":
    main()
