#!/usr/bin/env python
"""Flatten the run JSONs of the overnight study (and the earlier runs it compares with) into one CSV.

    python experiments/export_runs.py      # writes results/overnight_runs.csv

One row per run; a linear probe gives one row per (label budget, labelled subset). Columns: the run's
configuration, validation and test accuracy (%), trainable parameters, first-layer diagnostics at
initialisation, device, git commit and wall time. LR-sweep and search runs are included and marked in
``role`` ("sweep" / "search"), since they were used for selection only.

Consolidation with Caleb's report: ``source`` is "ours" for every row here (his rows, once he shares his result files,
go in with "caleb"); ``caleb_name`` and ``caleb_input`` are his names for the option and the input, so one pivot
covers both studies; ``probe_head`` says which head a probe or frozen refit used, and ``C`` is the selected C when
that head was his (geo-eval-harness).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BASELINE_EXPS = ("E2", "E4", "E7", "E10", "E11")
EXP_PREFIXES = ("O-", "R1", "R3", "R4", "R5", "C1", "C2")   # overnight, round 3, consolidation with Caleb's report

# Caleb's names for the options his report shares with ours (frozen_adapters.py / finetune_fractions.py), so one table
# can hold both studies. Keys: (adapter, mode); an option absent here is ours only. In the frozen protocols split-stem
# trains both convolutions (his "separate conv + RGB conv trained") and split-stem-extra only the new one.
CALEB_NAMES = {
    ("rgb-only", "probe"): "RGB only", ("rgb-only", "finetune"): "RGB only",
    ("timm-repeat", "probe"): "timm tiling", ("timm-repeat", "frozen"): "timm tiling", ("timm-repeat", "finetune"): "timm tiling",
    ("blend-pca", "probe"): "PCA to 3 channels", ("blend-pcaw", "probe"): "PCA to 3 channels (unit variance)",
    ("pseudo-rgb-init-rgb", "frozen"): "1x1 conv to 3 channels", ("pseudo-rgb", "finetune"): "1x1 conv to 3 channels",
    ("mlp-w32-d1", "frozen"): "RGB + per-pixel MLP",
    ("split-stem-extra", "frozen"): "Separate conv for extra bands",
    ("split-stem", "frozen"): "Separate conv + RGB conv trained", ("split-stem", "finetune"): "Separate conv for extra bands",
}
CALEB_INPUT = {"native": "All bands", "rgbnir-c": "RGB+NIR", "rgbnir": "RGB+NIR (B02, B03, B04, B08 order; not his)"}
CALEB_HEAD = {"harness": "geo-eval-harness (his)", "caleb": "ours, his C grid", "fine": "ours, 15 penalties", "coarse": "ours, 5 penalties"}

COLS = ["exp", "role", "run_id", "dataset", "model", "adapter", "band_order", "mode", "schedule", "frozen_steps",
        "calib_mode", "band_dropout", "tag", "budget", "seed", "lr", "val_acc", "test_acc", "n_trainable_params",
        "diag_init_cka", "diag_init_log_var_ratio_abs", "device", "git_sha", "wall_time_s",
        "source", "caleb_name", "caleb_input", "probe_head", "C"]


def main() -> None:
    rows = []
    exps = sorted(d.name for d in RES.iterdir() if d.is_dir() and (d.name.startswith(EXP_PREFIXES) or d.name in BASELINE_EXPS))
    for exp in exps:
        role = "sweep" if exp.startswith(("O-LR", "R3-lr", "R5-lr")) or exp.endswith("-lr") else "search" if exp in ("O-A2", "O-CS") else "result"
        for f in sorted((RES / exp).glob("*.json")):
            if f.name.startswith("summary_"):
                continue
            r = json.loads(f.read_text())
            c = r["config"]
            d = r.get("diag_init") or {}
            base = {"exp": exp, "role": role, "run_id": r.get("run_id", f.stem), "dataset": c.get("dataset"),
                    "model": c.get("model"), "adapter": c.get("adapter"), "band_order": c.get("band_order", "native"),
                    "mode": c.get("mode"), "schedule": c.get("schedule", ""), "frozen_steps": c.get("frozen_steps", ""),
                    "calib_mode": c.get("calib_mode", ""), "band_dropout": c.get("band_dropout", 0), "tag": c.get("tag", ""),
                    "lr": c.get("lr", ""), "n_trainable_params": r.get("n_trainable_params", ""),
                    "diag_init_cka": d.get("cka", ""), "diag_init_log_var_ratio_abs": d.get("log_var_ratio_abs_mean", ""),
                    "device": r.get("device", ""), "git_sha": r.get("git_sha", ""), "wall_time_s": r.get("wall_time_s", ""),
                    "source": "ours", "caleb_name": CALEB_NAMES.get((c.get("adapter"), c.get("mode")), ""),
                    "caleb_input": CALEB_INPUT.get(c.get("band_order", "native"), ""),
                    "probe_head": CALEB_HEAD.get(c.get("probe_l2", "coarse"), "") if c.get("mode") in ("probe", "frozen", "bnstat", "lfonly") else "",
                    "C": r.get("C", "")}
            if "probe" in r:
                for p in r["probe"]:
                    rows.append({**base, "budget": p["budget"], "seed": p["seed"], "C": p.get("C", ""),
                                 "val_acc": round(100 * p["val_acc"], 3), "test_acc": round(100 * p["test_acc"], 3)})
            elif "test_acc" in r:
                rows.append({**base, "budget": c.get("budget"), "seed": c.get("seed"),
                             "val_acc": round(100 * r["val_acc"], 3), "test_acc": round(100 * r["test_acc"], 3)})
    out = RES / "overnight_runs.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} rows from {len(exps)} experiments")


if __name__ == "__main__":
    main()
