#!/usr/bin/env python
"""One figure for the Slack update to Caleb: frozen network (linear probe) vs whole network fine-tuned, four inputs,
Similar-but-Different, 10% labels, mean with 95% t-interval.

    python experiments/make_caleb_story_plot.py      # writes results/caleb_story.png

Per bar, the unit of the interval:
  frozen   timm, residual bands: the 5 labelled subsets of R1-base-p; composites: the 3 subsets of O-B2;
           + SSL: the 5 pretraining runs (R1-p-bp-*, R1s-p-bp-*, 2,000 steps), each averaged over its 3 subsets
  fine-tuned  5 seeds each (E2, R3-ft, E11, R1-ft-bp-* + R1s-ft-bp-*)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("CHADAPT_RESULTS", ROOT / "results"))
MODELS = {"resnet50": "ResNet-50", "vit_small_patch16_224": "ViT-S/16"}
BUDGET = 0.1
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # dataviz reference palette, slots 1-4 in order
LABELS = [
    "timm default: the RGB filters tiled across all bands",
    "4 false-colour composites (natural, colour-infrared, SWIR, agriculture), embeddings concatenated",
    "residual bands: each non-RGB band replaced by the part RGB and shorter-wavelength bands can't predict",
    "residual bands + SSL pretraining of the whole network: reconstruct hidden non-RGB bands",
]


def runs(exp, pred):
    for f in sorted((RES / exp).glob("sbd_*.json")):
        r = json.loads(f.read_text())
        if pred(f.name, r["config"]):
            yield r


def is_model(c, model):
    return c["model"].split(".")[0] == model


def frozen(i, model):
    if i in (0, 2):     # untrained probes: one value per labelled subset
        adapter = "timm-repeat" if i == 0 else "spectral-whiten"
        r = next(runs("R1-base-p", lambda n, c: is_model(c, model) and c["adapter"] == adapter and c["seed"] == 0))
        return [100 * p["test_acc"] for p in r["probe"] if p["budget"] == BUDGET]
    if i == 1:
        r = next(runs("O-B2", lambda n, c: is_model(c, model) and c["adapter"] == "ens-natural+cir+swirc+agri"))
        return [100 * p["test_acc"] for p in r["probe"] if p["budget"] == BUDGET]
    out = []            # SSL: one value per pretraining run, averaged over its labelled subsets
    for exp in ("R1-p-bp-r", "R1s-p-bp-r", "R1-p-bp-v", "R1s-p-bp-v"):
        for r in runs(exp, lambda n, c: is_model(c, model) and c["adapter"] == "spectral-whiten"
                      and c.get("lf_obj") == "bandpred" and c.get("lf_steps") == 2000 and not c.get("lf_rgb_only")):
            out.append(np.mean([100 * p["test_acc"] for p in r["probe"] if p["budget"] == BUDGET]))
    return out


def finetuned(i, model):
    spec = [(("E2",), "timm-repeat"), (("R3-ft",), "mv-concat-learned"), (("E11",), "spectral-whiten"),
            (("R1-ft-bp-r", "R1s-ft-bp-r", "R1-ft-bp-v", "R1s-ft-bp-v"), "spectral-whiten")][i]
    lr = json.loads((RES / "lr_choice.json").read_text())
    out = []
    for exp in spec[0]:
        for r in runs(exp, lambda n, c: is_model(c, model) and c["adapter"] == spec[1] and c["budget"] == BUDGET
                      and c.get("band_order", "native") == "native" and not c.get("band_dropout") and not c.get("epochs")
                      and not c.get("extra_steps") and not c.get("calib_mode")):
            if "lr_warmup_steps" not in r:      # runs before the warmup-as-fraction change (decisions, 2026-11-14)
                continue
            c = r["config"]
            if i == 3:
                if not (c.get("lf_obj") == "bandpred" and c.get("lf_steps") == 2000 and not c.get("lf_rgb_only")):
                    continue
            elif c.get("lf_obj"):
                continue
            if i in (0, 2) and abs(c["lr"] - lr[c["model"]]["timm-repeat" if i == 0 else "split-stem"]) > 1e-12:
                continue
            out.append(100 * r["test_acc"])
    return out


def ci(v):
    v = np.asarray(v)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 9.2), sharey=True, facecolor=SURFACE)
    width, gap = 0.19, 0.02
    report = []
    for ax, (title, get) in zip(axes, [("frozen network (linear probe)", frozen), ("whole network fine-tuned", finetuned)]):
        ax.set_facecolor(SURFACE)
        for gi, model in enumerate(MODELS):
            for i in range(4):
                v = get(i, model)
                m, h = float(np.mean(v)), ci(v)
                report.append((title, MODELS[model], i, len(v), round(m, 1), round(h, 1)))
                x = gi + (i - 1.5) * (width + gap)
                ax.bar(x, m, width, color=COLOURS[i], edgecolor=SURFACE, linewidth=2, zorder=3,
                       label=LABELS[i] if (gi == 0 and get is frozen) else None)
                ax.errorbar(x, m, yerr=h, fmt="none", ecolor=INK, elinewidth=1.3, capsize=3, zorder=4)
                ax.text(x, m + h + 0.8, f"{m:.0f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS.values(), fontsize=11, color=INK)
        ax.set_title(title, fontsize=12.5, color=INK, loc="left")
        ax.set_ylim(0, 95)
        ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(axis="y", length=0, colors=INK2)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("test accuracy (%)", color=INK2)
    fig.legend(loc="upper left", ncol=1, frameon=False, fontsize=10.5, bbox_to_anchor=(0.05, 0.325))
    notes = [
        "Similar-but-Different (12 Sentinel-2 bands), 10% of the labels. Bars: mean; whiskers: 95% confidence interval over 5 seeds",
        "(frozen composites: 3 labelled subsets).",
        "Frozen panel: nothing but the linear classifier is trained, so residual bands add almost nothing to RGB (their extra filters start",
        "at 0.1x the nearest RGB filter and only become useful once trained).",
        "Fine-tuned composites: one shared network sees each composite through its own learned 1x1 conv; embeddings concatenated.",
        "SSL pretraining: 2,000 steps on the unlabeled training images, before any labels. Shown: reconstruct hidden non-RGB bands, the",
        "best of 7 objectives on validation. Also tried: reconstruct masked patches; distill the RGB model (pooled features, or per patch);",
        "agreement between two random band subsets (with or without an RGB-distillation anchor); reconstruct bands + distill.",
    ]
    fig.text(0.05, 0.175, "\n".join(notes), fontsize=9, color=INK2, va="top", linespacing=1.45)
    fig.tight_layout(rect=(0.02, 0.33, 1, 1))
    out = RES / "caleb_story.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    for row in report:
        print(row)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
