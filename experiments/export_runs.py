#!/usr/bin/env python
"""Flatten the run JSONs of the overnight study (and the earlier runs it compares with) into one CSV.

    python experiments/export_runs.py      # writes results/overnight_runs.csv

One row per run; a linear probe gives one row per (label budget, labelled subset). Columns: the run's
configuration, validation and test accuracy (%), trainable parameters, first-layer diagnostics at
initialisation, device, git commit and wall time. LR-sweep and search runs are included and marked in
``role`` ("sweep" / "search"), since they were used for selection only.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BASELINE_EXPS = ("E2", "E4", "E7", "E10", "E11")
COLS = ["exp", "role", "run_id", "dataset", "model", "adapter", "band_order", "mode", "schedule", "frozen_steps",
        "calib_mode", "band_dropout", "tag", "budget", "seed", "lr", "val_acc", "test_acc", "n_trainable_params",
        "diag_init_cka", "diag_init_log_var_ratio_abs", "device", "git_sha", "wall_time_s"]


def main() -> None:
    rows = []
    exps = sorted(d.name for d in RES.iterdir() if d.is_dir() and (d.name.startswith("O-") or d.name in BASELINE_EXPS))
    for exp in exps:
        role = "sweep" if exp.startswith("O-LR") else "search" if exp in ("O-A2", "O-CS") else "result"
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
                    "device": r.get("device", ""), "git_sha": r.get("git_sha", ""), "wall_time_s": r.get("wall_time_s", "")}
            if "probe" in r:
                for p in r["probe"]:
                    rows.append({**base, "budget": p["budget"], "seed": p["seed"],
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
