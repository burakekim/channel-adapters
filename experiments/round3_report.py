#!/usr/bin/env python
"""Tables, figures and the run CSV for round 3, from results/*/*.json only.

    python experiments/round3_report.py

Writes results/round3_tables.md (one table per dataset and regime, plus the label-free summaries),
results/round3_*.png and results/round3_runs.csv. Deltas are paired by seed against timm's tiling (Δt)
and against spectral-whiten without a label-free phase (Δw, the best input-layer method so far), in the same
dataset, regime, model and label budget; * when the 95% t-interval excludes zero. Probe rows are averaged over
labelled subsets within a run, so a probe has one value per run seed.
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "experiments"))
from overnight_report import compact  # noqa: E402

MODELS = ("resnet50", "vit_small_patch16_224")
NAMES = {"resnet50": "ResNet-50", "vit_small_patch16_224": "ViT-S/16"}
LF_NAMES = {"bandpred": "band prediction", "maskpatch": "masked patches", "distill": "distillation",
            "distill-patch": "patch distillation", "consist": "consistency", "consist-anchor": "consistency + RGB anchor",
            "distill+bandpred": "distillation + band prediction"}
EXPS_PREFIX = ("R", "O-", "E2", "E4", "E7", "E10", "E11")
SKIP = ("O-A2", "O-CS")


def regime(mode: str) -> str | None:
    return {"probe": "frozen-none", "bnstat": "frozen-none", "frozen": "frozen-adapter", "finetune": "finetune",
            "segfrozen": "frozen-adapter", "segft": "finetune"}.get(mode)


def method(c: dict) -> str:
    name = c["adapter"]
    if c.get("lf_obj"):
        name += f" +LF {c['lf_obj']} {c['lf_steps']}" + (" RGB-only" if c.get("lf_rgb_only") else "") \
            + (f" on {c['lf_pool']}" if c.get("lf_pool", "train") != "train" else "")
    if c.get("extra_steps"):
        name += f" +{c['extra_steps']} extra steps"
    if c.get("calib_source"):
        name += f" (transform fitted on {c['calib_source']})"
    if c["mode"] == "frozen":
        if c.get("schedule", "joint") != "joint":
            name += f" [{c['schedule']}]"
        if c.get("frozen_steps", 485) not in (485, 980):
            name += f" [{c['frozen_steps']} steps]"
    if c.get("tag"):
        name += f" [{c['tag']}]"
    if c.get("band_dropout"):
        name += f" +band-dropout{c['band_dropout']:g}"
    if c.get("calib_mode"):
        name += f" +calib-{c['calib_mode']}"
    if c.get("band_order", "native") != "native":
        name += f" ({c['band_order']})"
    return name


def load(results_only=True) -> list[dict]:
    rows = []
    for d in sorted(RES.iterdir()):
        if not d.is_dir() or not d.name.startswith(EXPS_PREFIX) or d.name in SKIP:
            continue
        sweep = d.name.startswith(("O-LR", "R1-scr", "R2-lr", "R3-lr", "R5-lrv", "R2s-lr"))
        for f in d.glob("*.json"):
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            c = r["config"]
            reg = regime(c["mode"])
            if c["mode"] == "lfonly":
                rows.append({"exp": d.name, "role": "label-free", "config": c, "record": r})
                continue
            if reg is None or r.get("diverged"):
                continue
            if d.name in ("E2", "E7", "E10") and c["budget"] < 1.0 and "lr_warmup_steps" not in r:
                continue
            base = {"exp": d.name, "role": "sweep" if sweep else "result", "regime": reg, "dataset": c["dataset"],
                    "model": c["model"].split(".")[0], "method": method(c), "adapter": c["adapter"],
                    "band_order": c.get("band_order", "native"), "mode": c["mode"], "n_trainable": r.get("n_trainable_params"),
                    "lr": c.get("lr"), "device": r.get("device"), "git_sha": r.get("git_sha"), "wall": r.get("wall_time_s"),
                    "config": c}
            if "probe" in r:
                by = collections.defaultdict(list)
                for p in r["probe"]:
                    by[p["budget"]].append(p)
                for b, ps in by.items():
                    rows.append({**base, "budget": b, "seed": c["seed"], "val": 100 * np.mean([p["val_acc"] for p in ps]),
                                 "test": 100 * np.mean([p["test_acc"] for p in ps]), "n_subsets": len(ps)})
            elif "test_acc" in r:
                rows.append({**base, "budget": c["budget"], "seed": c["seed"], "val": 100 * r["val_acc"],
                             "test": 100 * r["test_acc"]})
    return rows


def paired(a: dict, b: dict):
    s = sorted(set(a) & set(b))
    if not s:
        return None
    d = np.array([a[k] - b[k] for k in s])
    if len(d) < 2:
        return d.mean(), float("nan"), len(d)
    return d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)), len(d)


def fmt(x):
    if x is None:
        return "—"
    m, h, n = x
    star = "*" if np.isfinite(h) and abs(m) > h else ""
    return f"{m:+.1f}{star}" if n > 1 else f"{m:+.1f} (n=1)"


REF = ("timm-repeat", "split-stem", "spectral-whiten", "rgb-only")
KEY_LF = ("spectral-whiten +LF bandpred 2000", "spectral-whiten +LF bandpred 10000", "spectral-whiten +LF bandpred 2000 RGB-only",
          "spectral-whiten +2000 extra steps", "spectral-whiten +10000 extra steps", "timm-repeat +LF bandpred 2000",
          "split-stem +LF bandpred 2000", "spectral-whiten +LF bandpred 2000 on pool", "spectral-whiten +LF bandpred 10000 on pool")


def lf_summary(rows, short: bool = False) -> str:
    """Does a label-free phase help? Each label-free row against the same input option without it."""
    res = [r for r in rows if r["role"] == "result"]
    acc = collections.defaultdict(dict)
    for r in res:
        acc[(r["regime"], r["model"], r["budget"], r["method"] + ("" if r["dataset"] == "sbd" else f" [{r['dataset']}]"))][r["seed"]] = r["test"]
    lines = ["\n### Label-free phase: gain over the same input option without it (Similar-but-Different; So2Sat rows marked)\n",
             "Δ is paired by seed (label-free seed = run seed, 0-2) against the same input option with no label-free phase; "
             "Δw against spectral-whiten without it. Probes: one value per run seed (mean over 3 labelled subsets); "
             "probe baselines have one run, so their Δ has no interval.\n",
             "| regime | model | labels | method | test acc | Δ same input, no phase | Δw |", "|---|---|---|---|---:|---:|---:|"]
    for (reg, model, budget, m), v in sorted(acc.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2], kv[0][3])):
        if "+LF" not in m and "extra steps" not in m:
            continue
        if short and m.replace(" [so2sat-lcz]", "") not in KEY_LF:
            continue
        tag = " [so2sat-lcz]" if m.endswith("[so2sat-lcz]") else ""
        base = acc.get((reg, model, budget, m.split(" +")[0] + tag), {})
        w = acc.get((reg, model, budget, "spectral-whiten" + tag), {})
        vals = np.array(list(v.values()))
        lines.append(f"| {reg} | {NAMES.get(model, model)} | {budget:.0%} | {m} | {vals.mean():.1f} ± "
                     f"{vals.std(ddof=1) if len(vals) > 1 else 0:.1f} (n={len(vals)}) | {fmt(paired(v, base))} | {fmt(paired(v, w))} |")
    return "\n".join(lines) + "\n"


def lf_diagnostics(rows, short: bool = False) -> str:
    lf = [r for r in rows if r["role"] == "label-free" and (not short or r["exp"].startswith(("R1-lf", "R1s-lf", "R2-lf")))]
    lines = ["\n### Label-free phase: diagnostics right after the phase (probe at 100% labels, validation accuracy)\n",
             "all bands: the adapted model; RGB, original layer: the adapted backbone fed R, G, B through the untouched "
             "pretrained first layer (forgetting: compare with RGB only, 58-61 without any phase); extra bands "
             "mean-imputed: the adapted model with the non-RGB bands set to their mean; sensitivity: relative change of "
             "the pooled features when they are. Mean over runs (seeds and, for screening, learning rates are rows).\n",
             "| exp | model | input | objective | steps | lr | runs | all bands | RGB, original layer | extra bands mean-imputed | sensitivity |",
             "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    g = collections.defaultdict(list)
    for r in lf:
        c, rec = r["config"], r["record"]
        if "probe_all" not in rec:
            continue
        key = (r["exp"], c["model"].split(".")[0], c["adapter"], c["lf_obj"] + (" (RGB only)" if c.get("lf_rgb_only") else "")
               + (f" ({c['lf_pool']})" if c.get("lf_pool", "train") != "train" else ""),
               c["lf_steps"], c["lf_lr"])
        g[key].append((rec["probe_all"]["val_acc"], rec["probe_rgb_original_layer"]["val_acc"],
                       rec["probe_extra_mean_imputed"]["val_acc"], rec["extra_band_sensitivity"]))
    for k, v in sorted(g.items()):
        a = np.array(v)
        lines.append(f"| {k[0]} | {NAMES.get(k[1], k[1])} | {k[2]} | {k[3]} | {k[4]} | {k[5]:g} | {len(v)} | "
                     f"{100 * a[:, 0].mean():.1f} | {100 * a[:, 1].mean():.1f} | {100 * a[:, 2].mean():.1f} | {a[:, 3].mean():.2f} |")
    return "\n".join(lines) + "\n"


def tables(rows, short: bool = False) -> str:
    res = [{**r, "test": r["test"]} for r in rows if r["role"] == "result"
           and (not short or r["exp"].startswith("R") or r["method"] in REF)]
    md = ["# Round 3: generated tables\n",
          "Test accuracy (%), mean ± SD over seeds. Cells: mean ± SD (Δt / Δs), where here **Δs is the paired difference "
          "to spectral-whiten without a label-free phase** (not split-stem). Generated by experiments/round3_report.py.\n"]
    for ds, title in (("sbd", "Similar-but-Different"), ("so2sat-lcz", "So2Sat LCZ42, official test set (24,188 images)"),
                      ("dl4gam", "DL4GAM Alps glacier segmentation (glacier IoU in %, 534 test patches)")):
        for reg, rtitle in (("frozen-none", "frozen network, no training (probe)"),
                            ("frozen-adapter", "frozen network, trained first layer + head"),
                            ("finetune", "full fine-tuning")):
            keep = (lambda r, d=ds, g=reg: r["dataset"] == d and r["regime"] == g and r["exp"].startswith(("R", "E2", "E11", "O-FR"))
                    and not r["exp"].startswith("O-FRalt") and not r["exp"].startswith("O-FRep"))
            sub = [r for r in res if keep(r)]
            if not sub:
                continue
            budgets = tuple(sorted({r["budget"] for r in sub}, reverse=True))
            md.append(compact(sub, lambda r: True, f"{title}: {rtitle}", "timm-repeat", "spectral-whiten",
                              models=MODELS, budgets=budgets))
    md.append(lf_summary(rows, short))
    md.append(lf_diagnostics(rows, short))
    return "\n".join(md)


def export_csv(rows):
    out = RES / "round3_runs.csv"
    cols = ["exp", "role", "dataset", "model", "regime", "mode", "method", "adapter", "band_order", "budget", "seed", "lr",
            "val", "test", "n_trainable", "device", "git_sha", "wall"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["lf_obj", "lf_steps", "lf_lr", "lf_rgb_only"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            if r["role"] == "label-free":
                c, rec = r["config"], r["record"]
                w.writerow({"exp": r["exp"], "role": "label-free", "dataset": c["dataset"], "model": c["model"],
                            "mode": "lfonly", "method": method(c), "adapter": c["adapter"], "budget": 1.0, "seed": c["seed"],
                            "val": round(100 * rec.get("val_acc", float("nan")), 3),
                            "test": round(100 * rec.get("test_acc", float("nan")), 3), "device": rec.get("device"),
                            "git_sha": rec.get("git_sha"), "wall": rec.get("wall_time_s"), "lf_obj": c["lf_obj"],
                            "lf_steps": c["lf_steps"], "lf_lr": c["lf_lr"], "lf_rgb_only": c.get("lf_rgb_only")})
            else:
                c = r["config"]
                w.writerow({**{k: r.get(k) for k in cols}, "val": round(r["val"], 3), "test": round(r["test"], 3),
                            "model": c["model"], "lf_obj": c.get("lf_obj", ""), "lf_steps": c.get("lf_steps", ""),
                            "lf_lr": c.get("lf_lr", ""), "lf_rgb_only": c.get("lf_rgb_only", "")})
    return out


def fig_lf(rows, plt):
    """Gain of the label-free phase (band prediction) over spectral-whiten without it, by steps and budget."""
    res = [r for r in rows if r["role"] == "result" and r["dataset"] == "sbd"]
    acc = collections.defaultdict(dict)
    for r in res:
        acc[(r["regime"], r["model"], r["budget"], r["method"])][r["seed"]] = r["test"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharey=False)
    for i, model in enumerate(MODELS):
        for j, reg in enumerate(("frozen-none", "frozen-adapter", "finetune")):
            ax = axes[i, j]
            for b, col in ((1.0, "#4C78A8"), (0.1, "#F58518"), (0.01, "#E45756")):
                pts = []
                for steps in (500, 2000, 10000):
                    m = f"spectral-whiten +LF bandpred {steps}"
                    d = paired(acc.get((reg, model, b, m), {}), acc.get((reg, model, b, "spectral-whiten"), {}))
                    if d:
                        pts.append((steps, d[0], d[1] if np.isfinite(d[1]) else 0))
                if pts:
                    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", capsize=3,
                                color=col, label=f"{b:.0%} labels")
                cm = paired(acc.get((reg, model, b, "spectral-whiten +2000 extra steps"), {}),
                            acc.get((reg, model, b, "spectral-whiten"), {}))
                if cm and reg == "finetune":
                    ax.scatter([2000], [cm[0]], marker="x", color=col, s=50)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xscale("log")
            ax.set_title(f"{NAMES[model]}, {reg}", fontsize=9)
            ax.set_xlabel("label-free steps (band prediction)")
            ax.set_ylabel("Δ test acc vs spectral-whiten (points)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
    fig.suptitle("Label-free whole-network phase: gain over the best input-layer method (x: 2,000 extra supervised steps)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(RES / "round3_labelfree.png", dpi=150)
    plt.close(fig)


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = load()
    (RES / "round3_tables.md").write_text(tables(rows))
    (RES / "round3_tables_short.md").write_text(tables(rows, short=True))
    out = export_csv(rows)
    try:
        fig_lf(rows, plt)
    except Exception as e:
        print("figure failed:", repr(e))
    print(f"wrote results/round3_tables.md, {out.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
