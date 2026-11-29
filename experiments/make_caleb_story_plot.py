#!/usr/bin/env python
"""One figure for the Slack update to Caleb: frozen network vs fine-tuned, four inputs, Similar-but-Different, 10% labels.

    python experiments/make_caleb_story_plot.py      # writes results/caleb_story.png

Numbers are read from results/round3_runs.csv (mean over all seeds of each method; the composite probe is one run).
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("CHADAPT_RESULTS", ROOT / "results"))
MODELS = {"resnet50.a1_in1k": "ResNet-50", "vit_small_patch16_224.augreg_in21k": "ViT-S/16"}
# (label, method in the frozen-probe regime, method in the fine-tuned regime, colour); colours are the first four
# categorical slots of the dataviz reference palette, in order (validated adjacent, light mode)
INPUTS = [
    ("timm default", "timm-repeat", "timm-repeat", "#2a78d6"),
    ("4 composites, embeddings joined", "ens-natural+cir+swirc+agri", "mv-concat-learned", "#eb6834"),
    ("extra bands get only what RGB can't predict", "spectral-whiten", "spectral-whiten", "#1baf7a"),
    ("same + SSL pretraining (fill in hidden bands)", "spectral-whiten +LF bandpred 2000", "spectral-whiten +LF bandpred 2000", "#eda100"),
]
BUDGET = 0.1
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def value(d, mode, method, model):
    x = d[(d["mode"] == mode) & (d.method == method) & (d.model == model) & (d.budget == BUDGET)]
    if mode == "probe" and method == "timm-repeat":
        x = x[x.exp == "R1-base-p"]     # the probe run of the label-free study's baselines (same protocol as the SSL rows)
    if x.empty:
        raise SystemExit(f"no rows for {mode} {method} {model}")
    return x.test.mean()


def main():
    d = pd.read_csv(RES / "round3_runs.csv")
    d = d[(d.dataset == "sbd") & (d.role == "result") & (d.band_order == "native")]
    panels = [("Frozen network\n(only a linear classifier is trained)", "probe", 1),
              ("Whole network fine-tuned", "finetune", 2)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True, facecolor=SURFACE)
    width, gap = 0.19, 0.02
    for ax, (title, mode, col) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        for gi, model in enumerate(MODELS):
            for i, (label, m_probe, m_ft, colour) in enumerate(INPUTS):
                v = value(d, mode, m_probe if mode == "probe" else m_ft, model)
                x = gi + (i - 1.5) * (width + gap)
                ax.bar(x, v, width, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3,
                       label=label if (gi == 0 and col == 1) else None)
                ax.text(x, v + 1.0, f"{v:.0f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(MODELS.values(), fontsize=11, color=INK)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        ax.set_ylim(0, 95)
        ax.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(INK2)
        ax.tick_params(axis="y", length=0, colors=INK2)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Test accuracy (%)", color=INK2)
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Pretraining and composites help a lot when the network is frozen, little once it is fine-tuned",
                 x=0.06, ha="left", fontsize=13, color=INK, y=0.995)
    fig.text(0.06, 0.915, "Similar-but-Different, 10% of the labels. Mean over 5 seeds (frozen composites: one run).",
             fontsize=10, color=INK2)
    fig.tight_layout(rect=(0.02, 0.1, 1, 0.9))
    out = RES / "caleb_story.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
