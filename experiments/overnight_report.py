#!/usr/bin/env python
"""Tables and figures for the overnight study, from results/*/*.json only.

    python experiments/overnight_report.py          # writes results/overnight_tables.md and results/overnight_*.png

Regimes
  frozen-none     network frozen, nothing trained but a logistic-regression head (mode probe / bnstat)
  frozen-adapter  network frozen, adapter + head trained (mode frozen, Caleb's protocol)
  partial         part of the network trained (normtune, stage1tune, lora<r>)
  finetune        everything trained (mode finetune)

Deltas are paired by seed (for probes: by labelled subset) against timm-repeat and split-stem in the
same regime, setting and band input; ``*`` marks a 95% t-interval that excludes zero, ``n`` is the
number of paired seeds. In frozen-none split-stem is identical to rgb-only, so rgb-only is its stand-in.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_MD = RES / "overnight_tables.md"
FT_EXPS = ("E2", "E7", "E11", "E10")         # earlier full fine-tunes reused as baselines / comparisons
MODELS = {"resnet50": "ResNet-50", "vit_small_patch16_224": "ViT-S/16"}
OTHER_MODELS = {"vit_small_patch14_dinov2": "DINOv2 ViT-S/14", "convnext_tiny": "ConvNeXt-T"}
TOTAL_PARAMS = {"resnet50": 23.53e6, "vit_small_patch16_224": 21.62e6, "vit_small_patch14_dinov2": 21.57e6,
                "convnext_tiny": 27.83e6}   # 10-class timm-repeat models (from run records)


def short(model: str) -> str:
    return model.split(".")[0]


def regime(mode: str) -> str | None:
    if mode in ("probe", "bnstat"):
        return "frozen-none"
    if mode == "frozen":
        return "frozen-adapter"
    if mode in ("normtune", "stage1tune") or re.fullmatch(r"lora\d+", mode):
        return "partial"
    if mode == "finetune":
        return "finetune"
    return None


def method_name(c: dict) -> str:
    """Everything that distinguishes a method within a regime, apart from model, budget and seed."""
    name = c["adapter"]
    if c["mode"] == "bnstat":
        name += " +BN-restat"
    if c.get("calib_mode"):
        name += f" +calib-{c['calib_mode']}"
    if c["mode"] == "frozen":
        if c.get("schedule", "joint") != "joint":
            name += f" [{c['schedule']}]"
        if c.get("frozen_steps", 485) != 485:
            name += f" [{c['frozen_steps'] // 97} ep]"
    if regime(c["mode"]) == "partial":
        name = f"{c['mode']}: {name}"
    if c.get("band_dropout"):
        name += f" +band-dropout{c['band_dropout']:g}"
    if c.get("tag"):
        name += f" [{c['tag']}]"
    if c.get("band_order", "native") != "native":
        name += f" ({c['band_order']})"
    return name


def load() -> list[dict]:
    rows = []
    exps = [d.name for d in RES.iterdir() if d.is_dir() and (d.name.startswith("O-") or d.name in FT_EXPS)]
    for exp in exps:
        if exp in ("O-A2", "O-CS") or exp.startswith("O-LR"):
            continue      # the grouping search and the learning-rate sweeps are selection runs, not results
        for f in (RES / exp).glob("*.json"):
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            c = r["config"]
            reg = regime(c["mode"])
            if reg is None or c["dataset"] != "sbd":
                continue
            if exp in FT_EXPS and c["budget"] < 1.0 and "lr_warmup_steps" not in r:
                continue
            base = {"exp": exp, "regime": reg, "model": short(c["model"]), "method": method_name(c),
                    "adapter": c["adapter"], "band_order": c["band_order"], "mode": c["mode"],
                    "n_trainable": r.get("n_trainable_params"), "diag_init": r.get("diag_init"),
                    "diag_final": r.get("diag_final"), "wall": r.get("wall_time_s"), "n_views": r.get("n_views", 1),
                    "feature_dim": r.get("feature_dim")}
            if reg == "frozen-none":
                for p in r["probe"]:
                    rows.append({**base, "budget": p["budget"], "seed": p["seed"], "val": 100 * p["val_acc"],
                                 "test": 100 * p["test_acc"]})
            else:
                if r.get("diverged"):
                    continue
                rows.append({**base, "budget": c["budget"], "seed": c["seed"], "val": 100 * r["val_acc"],
                             "test": 100 * r["test_acc"]})
    return rows


def permutation_summary(rows) -> str:
    lines = ["\n### Frozen, no training: timm's tiling under 31 band orders (native + 30 random)\n",
             "| model | labels | native | median | min | max | range | SD over orders | mean SD over labelled subsets |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in MODELS:
        for budget in (1.0, 0.1):
            by = collections.defaultdict(list)
            for r in rows:
                if r["exp"] == "O-A1" and r["model"] == model and r["budget"] == budget:
                    by[r["band_order"]].append(r["test"])
            if not by:
                continue
            m = np.array([np.mean(v) for v in by.values()])
            within = np.mean([np.std(v, ddof=1) for v in by.values()]) if budget < 1 else float("nan")
            nat = np.mean(by["native"])
            lines.append(f"| {MODELS[model]} | {budget:.0%} | {nat:.1f} | {np.median(m):.1f} | {m.min():.1f} | {m.max():.1f} | "
                         f"{m.max() - m.min():.1f} | {m.std(ddof=1):.2f} | {'—' if np.isnan(within) else f'{within:.2f}'} |")
    return "\n".join(lines) + "\n"


def table(rows, keep, title, baseline_names, sort_budget=1.0, extra_cols=()):
    """One markdown table: method x (model, budget) mean +- sd, deltas to the baselines."""
    rows = [r for r in rows if keep(r) and not r["band_order"].startswith("random-")]
    acc = collections.defaultdict(dict)            # (method, model, budget, band) -> {seed: test}
    meta = {}
    for r in rows:
        band = "rgbnir" if r["band_order"] == "rgbnir" else "all"
        acc[(r["method"], r["model"], r["budget"], band)][r["seed"]] = r["test"]
        meta.setdefault((r["method"], r["model"]), r)
    settings = sorted({(k[1], k[2]) for k in acc}, key=lambda s: (s[0], -s[1]))
    methods = sorted({k[0] for k in acc})
    lines = [f"\n### {title}\n"]
    for model, budget in settings:
        lines.append(f"\n**{MODELS.get(model, OTHER_MODELS.get(model, model))}, {budget:.0%} labels**\n")
        lines.append("| method | test acc | n | Δ timm-repeat | Δ split-stem | trainable params |" + "".join(f" {c} |" for c in extra_cols))
        lines.append("|---|---:|---:|---:|---:|---:|" + "---:|" * len(extra_cols))
        out = []
        for m in methods:
            for band in ("all", "rgbnir"):
                v = acc.get((m, model, budget, band))
                if not v:
                    continue
                vals = np.array(list(v.values()))
                mean, sd = vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else float("nan"))
                deltas = []
                tags = "".join(re.findall(r" \[[^\]]+\]", m))       # same schedule / epochs as the row
                for bname in baseline_names:
                    bkey = (bname + tags + (f" ({band})" if band == "rgbnir" else ""), model, budget, band)
                    b = acc.get(bkey)
                    if not b or bkey[0] == m:
                        deltas.append("—")
                        continue
                    seeds = sorted(set(v) & set(b))
                    d = np.array([v[s] - b[s] for s in seeds])
                    if len(d) == 0:
                        deltas.append("—")
                    elif len(d) == 1:
                        deltas.append(f"{d[0]:+.1f} (n=1)")
                    else:
                        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                        star = "*" if abs(d.mean()) > half else ""
                        deltas.append(f"{d.mean():+.1f} ± {half:.1f}{star}")
                r0 = meta[(m, model)]
                ntr = r0["n_trainable"]
                ntr_s = ("head only" if r0["regime"] == "frozen-none" else
                         f"all ({TOTAL_PARAMS.get(model, 0) / 1e6:.1f}M)" if r0["regime"] == "finetune" else f"{ntr:,}")
                sd_s = f" ± {sd:.1f}" if np.isfinite(sd) else ""
                extra = "".join(f" {fn(r0)} |" for fn in extra_cols.values()) if extra_cols else ""
                out.append((mean, f"| {m} | {mean:.1f}{sd_s} | {len(vals)} | {deltas[0]} | {deltas[1]} | {ntr_s} |{extra}"))
        lines += [x[1] for x in sorted(out, key=lambda t: -t[0])]
    return "\n".join(lines) + "\n"


def summary_stats(rows, method, model, budget, reg):
    v = [r["test"] for r in rows if r["method"] == method and r["model"] == model and r["budget"] == budget and r["regime"] == reg]
    return (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else float("nan"), len(v)) if v else None


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
def fig_permutations(rows, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, model in zip(axes, MODELS):
        for j, budget in enumerate((1.0, 0.1)):
            perm = [r for r in rows if r["exp"] == "O-A1" and r["model"] == model and r["budget"] == budget]
            by = collections.defaultdict(list)
            for r in perm:
                by[r["band_order"]].append(r["test"])
            vals = [np.mean(v) for v in by.values()]
            x = np.full(len(vals), j) + np.linspace(-0.15, 0.15, len(vals))
            ax.scatter(x, vals, s=14, color="#4C78A8", alpha=0.8, label="timm tiling, 31 band orders" if j == 0 else None)
            for name, color, lab in (("blend-phys-vsn", "#F58518", "visible / SWIR / red edge+NIR"),
                                     ("rgb-only", "#54A24B", "RGB only")):
                v = [r["test"] for r in rows if r["method"] == name and r["model"] == model and r["budget"] == budget
                     and r["regime"] == "frozen-none"]
                if v:
                    ax.scatter([j + 0.3], [np.mean(v)], marker="D", s=40, color=color, label=lab if j == 0 else None)
        ax.set_xticks([0, 1], ["100% labels", "10% labels"])
        ax.set_title(f"{MODELS[model]}, frozen, no training")
        ax.set_ylabel("test accuracy (%)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(RES / "overnight_A1_band_permutations.png", dpi=150)
    plt.close(fig)


def fig_search(plt):
    recs = [json.loads(f.read_text()) for f in (RES / "O-A2").glob("sbd_*.json")] if (RES / "O-A2").exists() else []
    if not recs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"random": "#9D9D9D", "greedy-up": "#54A24B", "greedy-down": "#E45756", "tiling": "#4C78A8"}
    for ax, model in zip(axes, MODELS):
        rs = [r for r in recs if short(r["config"]["model"]) == model]
        for origin in ("random", "greedy-up", "greedy-down"):
            sel = [r for r in rs if r["origin"] == origin]
            ax.scatter([100 * r["val_acc"] for r in sel], [100 * r["test_acc"] for r in sel], s=12, alpha=0.7,
                       color=colors[origin], label=origin)
        for r in rs:
            if r["origin"] == "tiling" or r["origin"].startswith("phys"):
                ax.scatter([100 * r["val_acc"]], [100 * r["test_acc"]], s=50, marker="D",
                           color="#4C78A8" if r["origin"] == "tiling" else "#F58518")
                ax.annotate("timm" if r["origin"] == "tiling" else r["origin"][5:], (100 * r["val_acc"], 100 * r["test_acc"]),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"{MODELS[model]}: groupings of bands into 3 channels")
        ax.set_xlabel("validation accuracy (%)  [selection]")
        ax.set_ylabel("test accuracy (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "overnight_A2_grouping_search.png", dpi=150)
    plt.close(fig)


def fig_mismatch(rows, plt):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    for i, model in enumerate(MODELS):
        for j, (reg, label) in enumerate((("frozen-none", "frozen, no training"), ("frozen-adapter", "frozen + adapter"),
                                          ("finetune", "full fine-tune"))):
            ax = axes[i, j]
            groups = collections.defaultdict(list)
            for r in rows:
                if r["model"] == model and r["regime"] == reg and r["budget"] == 1.0 and r["diag_init"] and r["n_views"] == 1 \
                        and r["band_order"] == "native":
                    groups[r["method"]].append((r["diag_init"]["log_var_ratio_abs_mean"], r["diag_init"]["cka"], r["test"]))
            if not groups:
                ax.set_visible(False)
                continue
            xs = np.array([np.mean([g[0] for g in v]) for v in groups.values()])
            cs = np.array([np.mean([g[1] for g in v]) for v in groups.values()])
            ys = np.array([np.mean([g[2] for g in v]) for v in groups.values()])
            sc = ax.scatter(xs, ys, c=cs, cmap="viridis", vmin=0, vmax=1, s=22)
            rho = stats.spearmanr(xs, ys).correlation if len(xs) > 2 else float("nan")
            rho_c = stats.spearmanr(cs, ys).correlation if len(xs) > 2 else float("nan")
            ax.set_title(f"{MODELS[model]}, {label}\nSpearman with accuracy: mismatch {rho:+.2f}, CKA {rho_c:+.2f}; {len(xs)} methods",
                         fontsize=8)
            if i == 1:
                ax.set_xlabel("mean |log variance ratio| at init")
            if j == 0:
                ax.set_ylabel("test accuracy, 100% labels (%)")
            ax.grid(alpha=0.3)
    fig.colorbar(sc, ax=axes, label="linear CKA to the RGB first layer at init", shrink=0.8)
    fig.savefig(RES / "overnight_H_mismatch.png", dpi=150)
    plt.close(fig)


def fig_ensembles(rows, plt):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, model in zip(axes, MODELS):
        for budget, col in ((1.0, "#4C78A8"), (0.1, "#F58518")):
            pts = collections.defaultdict(list)
            for r in rows:
                if r["regime"] == "frozen-none" and r["model"] == model and r["budget"] == budget and r["band_order"] == "native" \
                        and r["exp"] in ("O-B1", "O-B2") and r["mode"] == "probe":
                    pts[(r["method"], r["n_views"])].append(r["test"])
            for (m, k), v in pts.items():
                ax.scatter([k + (0.08 if budget < 1 else -0.08)], [np.mean(v)], s=14, color=col, alpha=0.7)
            best = {}
            for (m, k), v in pts.items():
                best[k] = max(best.get(k, -1), np.mean(v))
            ks = sorted(best)
            ax.plot(ks, [best[k] for k in ks], color=col, label=f"best per K, {budget:.0%} labels")
            ctrl = pts.get(("ens-natural+natural", 2))
            if ctrl:
                ax.scatter([2], [np.mean(ctrl)], marker="x", color="k", s=40, label="natural twice (control)" if budget == 1.0 else None)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("views K (forward passes of the frozen network)")
        ax.set_ylabel("test accuracy (%)")
        ax.set_title(f"{MODELS[model]}: composites, embeddings concatenated")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "overnight_B_ensembles.png", dpi=150)
    plt.close(fig)


def fig_params(rows, plt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    marks = {"frozen-adapter": ("o", "#4C78A8"), "partial": ("s", "#F58518"), "finetune": ("^", "#E45756")}
    for ax, model in zip(axes, MODELS):
        for reg, (mk, col) in marks.items():
            groups = collections.defaultdict(list)
            for r in rows:
                ntr = r["n_trainable"] or (TOTAL_PARAMS[model] if reg == "finetune" else None)
                if r["model"] == model and r["regime"] == reg and r["budget"] == 1.0 and r["band_order"] == "native" \
                        and ntr and r["adapter"] in ("timm-repeat", "split-stem", "spectral-whiten") \
                        and "alternating" not in r["method"] and "20 ep" not in r["method"] and "+" not in r["method"]:
                    groups[(r["method"], ntr)].append(r["test"])
            for (m, n), v in groups.items():
                ax.scatter([n], [np.mean(v)], marker=mk, color=col, s=30)
                ax.annotate(m.replace("timm-repeat", "timm").replace("split-stem", "split").replace("spectral-whiten", "whiten"),
                            (n, np.mean(v)), fontsize=6,
                            xytext=(2, 2), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("trainable parameters")
        ax.set_ylabel("test accuracy, 100% labels (%)")
        ax.set_title(MODELS[model])
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RES / "overnight_F_params.png", dpi=150)
    plt.close(fig)


def fig_epochs(rows, plt):
    fr = [r for r in rows if r["regime"] == "frozen-adapter" and r["budget"] == 1.0 and r["band_order"] == "native"]
    by = collections.defaultdict(list)
    for r in fr:
        steps = 485
        m = re.search(r"\[(\d+) ep\]", r["method"])
        if m:
            steps = int(m.group(1)) * 97
        base = re.sub(r" \[\d+ ep\]", "", r["method"])
        by[(r["model"], base, steps)].append(r["test"])
    bases = {(k[0], k[1]) for k in by if k[2] != 485}
    if not bases:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, model in zip(axes, MODELS):
        for (mdl, base) in sorted(bases):
            if mdl != model:
                continue
            pts = sorted((s // 97, np.mean(v), np.std(v)) for (m2, b2, s), v in by.items() if m2 == model and b2 == base)
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", capsize=3, label=base)
        ax.set_xscale("log")
        ax.set_xticks([5, 20, 50], ["5", "20", "50"])
        ax.set_xlabel("adapter epochs (frozen network)")
        ax.set_ylabel("test accuracy, 100% labels (%)")
        ax.set_title(MODELS[model])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "overnight_E_frozen_epochs.png", dpi=150)
    plt.close(fig)


def compact(rows, regime_keep, title, base_t, base_s, models=("resnet50", "vit_small_patch16_224"), exclude=lambda m: False,
            budgets=(1.0, 0.1), note="", top=None, always=()):
    """One ranked table for a regime: a column per (model, budget) with mean ± SD and the paired deltas to
    timm tiling and split-stem (Δt / Δs; * = 95% interval excludes zero); ranked by the mean Δt over the columns."""
    rows = [r for r in rows if regime_keep(r) and not r["band_order"].startswith("random-") and r["model"] in models]
    acc = collections.defaultdict(dict)
    meta = {}
    for r in rows:
        band = "rgbnir" if r["band_order"] == "rgbnir" else "all"
        acc[(r["method"], r["model"], r["budget"], band)][r["seed"]] = r["test"]
        meta.setdefault((r["method"], r["model"]), r)
    cols = [(m, b) for m in models for b in budgets]

    def delta(m, model, budget, band, bname):
        tags = "".join(re.findall(r" \[[^\]]+\]", m))
        prefix = m.split(": ")[0] + ": " if ": " in m else ""          # partial modes: same mode
        bkey = (prefix + bname + tags + (" (rgbnir)" if band == "rgbnir" else ""), model, budget, band)
        v, b = acc.get((m, model, budget, band)), acc.get(bkey)
        if not v or not b or bkey[0] == m:
            return None, ""
        seeds = sorted(set(v) & set(b))
        d = np.array([v[s] - b[s] for s in seeds])
        if len(d) == 0:
            return None, ""
        if len(d) == 1:
            return d[0], f"{d[0]:+.1f}"
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        return d.mean(), f"{d.mean():+.1f}{'*' if abs(d.mean()) > half else ''}"

    out = []
    for m in sorted({k[0] for k in acc}):
        if exclude(m):
            continue
        for band in ("all", "rgbnir"):
            cells, dts, ns, params = [], [], [], []
            for model, budget in cols:
                v = acc.get((m, model, budget, band))
                if not v:
                    cells.append("—")
                    continue
                vals = np.array(list(v.values()))
                sd = f" ± {vals.std(ddof=1):.1f}" if len(vals) > 1 else ""
                dt, dts_ = delta(m, model, budget, band, base_t)
                _, dss = delta(m, model, budget, band, base_s)
                if dt is not None:
                    dts.append(dt)
                ns.append(len(vals))
                extra = " / ".join(x for x in (f"Δt {dts_}" if dts_ else "", f"Δs {dss}" if dss else "") if x)
                cells.append(f"{vals.mean():.1f}{sd}" + (f" ({extra})" if extra else ""))
            if all(c == "—" for c in cells):
                continue
            for model in models:
                r0 = meta.get((m, model))
                if r0:
                    ntr = r0["n_trainable"]
                    params.append("head" if r0["regime"] == "frozen-none" else
                                  f"all" if r0["regime"] == "finetune" else f"{ntr / 1e3:,.0f}k")
            name = m + (" (RGB+NIR)" if band == "rgbnir" and "(rgbnir)" not in m else "")
            rank = np.mean(dts) if dts else (0.0 if base_t in m else -99)
            out.append((rank, f"| {name.replace('(rgbnir)', '(RGB+NIR)')} | " + " | ".join(cells) +
                        f" | {min(ns) if ns else 0}-{max(ns) if ns else 0} | {' / '.join(dict.fromkeys(params))} |"))
    head = "| method | " + " | ".join(f"{MODELS.get(mm, OTHER_MODELS.get(mm, mm))} {b:.0%}" for mm, b in cols) + " | seeds | trainable |"
    lines = [f"\n### {title}\n", note, "", head, "|---|" + "---:|" * len(cols) + "---:|---|"]
    ranked = sorted(out, key=lambda t: -t[0])
    if top is not None and len(ranked) > top:
        base_rows = tuple(f"| {n} " for n in (base_t, base_s) + tuple(always))
        keep = [x for i, x in enumerate(ranked) if i < top or x[1].startswith(base_rows)]
        lines += [x[1] for x in keep]
        lines.append(f"| ({len(ranked) - len(keep)} more rows in results/overnight_compact.md) |" + " |" * (len(cols) + 2))
    else:
        lines += [x[1] for x in ranked]
    return "\n".join(lines) + "\n"


def compact_tables(rows, top=None) -> str:
    import functools
    c = functools.partial(compact, top=top)
    md = ["# Overnight study: ranked tables per regime\n",
          "Test accuracy on Similar-but-Different (%), mean ± SD over seeds (frozen probes at 100% labels have one fit, "
          "so no SD). Δt / Δs: paired difference to timm tiling / split-stem in the same regime and setting; "
          "* when the 95% t-interval excludes zero. Rows ranked by the mean Δt over the columns. "
          "Generated by experiments/overnight_report.py.\n"]
    md.append(c(rows, lambda r: r["regime"] == "frozen-none", "Frozen, no training (logistic-regression head)",
                      "timm-repeat", "rgb-only",
                      exclude=lambda m: "BN-restat" in m or "calib" in m or m.startswith(("blend-rand", "blend-phys-v", "blend-phys-ns", "blend-phys-sv", "blend-phys-sn")),
                      note="Δs is to RGB only, which is what split-stem is when nothing is trained. Random projections, "
                           "four of the six physical-group orders, BatchNorm re-estimation and calibration are in the full tables."))
    md.append(c(rows, lambda r: r["regime"] == "frozen-none" and ("BN-restat" in r["method"] or "calib" in r["method"]
                                                                        or r["method"] in ("timm-repeat", "rgb-only")),
                      "Frozen, no training: BatchNorm re-estimation and label-free calibration", "timm-repeat", "rgb-only"))
    md.append(c(rows, lambda r: r["regime"] == "frozen-adapter" and "[" not in r["method"], "Frozen network, adapter + head trained "
                      "(Caleb's protocol: 5 adapter epochs, joint schedule)", "timm-repeat", "split-stem",
                      always=("split-stem-extra |", "mlp-w32-d1 |", "pseudo-rgb-init-rgb |"),
                      note="split-stem here is Caleb's separate conv + RGB (both convolutions train); split-stem-extra "
                           "is his separate conv (only the new convolution trains). [k ep] and [alternating] rows are "
                           "compared with timm / split-stem under the same schedule."))
    md.append(c(rows, lambda r: r["regime"] == "frozen-adapter" and "[" in r["method"], "Frozen network, other schedules: "
                      "20 and 50 adapter epochs, alternating (Caleb's), alternating with its own learning rate", "timm-repeat", "split-stem",
                      note="Each row is compared with timm / split-stem under the same schedule (no split-stem at 20 / 50 epochs or own-lr "
                           "alternating). The 5-epoch joint rows are in the table above."))
    md.append(c(rows, lambda r: r["regime"] == "partial", "Partial tuning", "timm-repeat", "split-stem",
                      note="Δ is to timm / split-stem under the same partial mode. For reference, frozen + adapter: timm "
                           "69.6 / 74.1 and full fine-tuning: timm 86.6 / 85.0 at 100% (ResNet-50 / ViT-S/16), see the other tables."))
    md.append(c(rows, lambda r: r["regime"] == "finetune" and r["exp"] != "E10" and
                      (r["exp"].startswith("O-") or r["adapter"] in ("timm-repeat", "split-stem", "rgb-only", "pseudo-rgb",
                                                                       "rgb-exact-tiled", "rgb-scaled-zero", "spectral-whiten")),
                      "Full fine-tuning", "timm-repeat", "split-stem",
                      always=("pseudo-rgb |", "pseudo-rgb-init-pca |", "mlp-w32-d1 |", "rgb-only |", "late-fusion |"),
                      exclude=lambda m: m.startswith("timm-repeat (random")))
    for reg, title, bs in (("frozen-none", "Other checkpoints: frozen, no training", "rgb-only"),
                           ("frozen-adapter", "Other checkpoints: frozen + adapter", "split-stem"),
                           ("finetune", "Other checkpoints: full fine-tuning", "split-stem")):
        md.append(c(rows, lambda r, g=reg: r["regime"] == g, title, "timm-repeat", bs,
                          models=("vit_small_patch14_dinov2", "convnext_tiny")))
    return "\n".join(md)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load()
    md = ["# Overnight study: generated tables\n",
          "Generated by `experiments/overnight_report.py` from results/*/*.json. Test accuracy, mean ± SD over seeds "
          "(probes: over labelled subsets; 100% probes have no sampling randomness, so n = 1). Δ: paired by seed, "
          "± half-width of the 95% t-interval, * when it excludes zero.\n"]
    md.append(permutation_summary(rows))
    md.append(table(rows, lambda r: r["regime"] == "frozen-none", "Frozen, no training (logistic-regression head)",
                    ("timm-repeat", "rgb-only")))
    md.append(table(rows, lambda r: r["regime"] == "frozen-adapter", "Frozen, adapter + head trained (Caleb's protocol)",
                    ("timm-repeat", "split-stem")))
    for mode in sorted({r["mode"] for r in rows if r["regime"] == "partial"}):
        md.append(table(rows, lambda r, m=mode: r["mode"] == m, f"Partial tuning: {mode}",
                        (f"{mode}: timm-repeat", f"{mode}: split-stem")))
    md.append(table(rows, lambda r: r["regime"] == "finetune" and r["exp"] != "E10" and
                    (r["exp"].startswith("O-") or r["adapter"] in ("timm-repeat", "split-stem", "rgb-only", "pseudo-rgb",
                                                                    "rgb-exact-tiled", "rgb-scaled-zero", "spectral-whiten")),
                    "Full fine-tuning", ("timm-repeat", "split-stem")))
    OUT_MD.write_text("\n".join(md))
    (RES / "overnight_compact.md").write_text(compact_tables(rows))
    (RES / "overnight_compact_top.md").write_text(compact_tables(rows, top=12))
    for fn in (fig_permutations, fig_mismatch, fig_params, fig_epochs, fig_ensembles):
        try:
            fn(rows, plt)
        except Exception as e:      # a figure must not stop the tables
            print(f"figure {fn.__name__} failed: {e!r}")
    fig_search(plt)
    print(f"wrote {OUT_MD} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
