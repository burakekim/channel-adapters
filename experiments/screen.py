#!/usr/bin/env python
"""Screening table for the second study: every option against timm's default, paired by seed.

    python experiments/screen.py                 # all settings
    python experiments/screen.py --mode stemtune
    python experiments/screen.py --base split-stem   # against another option

Reads results/E2, E6, E7 and E8* (fine-tunes and stemtunes only). For each setting
(dataset, mode, label budget, model) it prints the mean test accuracy of every option
and its paired difference from timm-repeat, with a 95% t-interval over the seeds both
have. A difference is marked * when the interval excludes zero.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EXPS = ("E2", "E6", "E7", "E8a", "E8b", "E8c", "E9a", "E9b", "E10", "E10s", "E11", "E11so", "E11s")
BASE = "timm-repeat"


def load() -> dict:
    acc = collections.defaultdict(dict)   # (dataset, mode, budget, model, adapter) -> {seed: test acc}
    for exp in EXPS:
        for f in (ROOT / "results" / exp).glob("*.json"):
            r = json.loads(f.read_text())
            c = r["config"]
            if c["mode"] not in ("finetune", "stemtune") or c["band_order"] != "native":
                continue
            if c.get("band_dropout"):
                continue
            if c["budget"] < 1.0 and "lr_warmup_steps" not in r:
                continue  # predates warmups as fractions of training (docs/decisions.md, 2026-11-14)
            acc[(c["dataset"], c["mode"], c["budget"], c["model"].split(".")[0], c["adapter"])][c["seed"]] = 100 * r["test_acc"]
    return acc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode")
    p.add_argument("--dataset")
    p.add_argument("--base", default=BASE)
    a = p.parse_args()
    acc = load()
    settings = sorted({k[:4] for k in acc}, key=lambda s: (s[0], s[1], -s[2], s[3]))
    wins = collections.Counter()
    for s in settings:
        if (a.mode and s[1] != a.mode) or (a.dataset and s[0] != a.dataset):
            continue
        base = acc.get((*s, a.base))
        if not base:
            continue
        print(f"\n{s[0]} {s[1]} budget={s[2]:g} {s[3]}   ({a.base}: {np.mean(list(base.values())):.1f}, n={len(base)})")
        rows = []
        for (ds, mode, b, m, ad), v in acc.items():
            if (ds, mode, b, m) != s or ad == a.base:
                continue
            seeds = sorted(set(v) & set(base))
            if not seeds:
                continue
            d = np.array([v[k] - base[k] for k in seeds])
            if len(d) > 1:
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            else:
                half = float("nan")
            clear = len(d) > 1 and abs(d.mean()) > half
            wins[ad] += int(clear and d.mean() > 0) - int(clear and d.mean() < 0)
            rows.append((d.mean(), ad, np.mean(list(v.values())), half, len(d), clear))
        for diff, ad, mean, half, n, clear in sorted(rows, reverse=True):
            print(f"  {ad:24s} {mean:5.1f}  {diff:+5.1f} ± {half:3.1f}{' *' if clear else '  '}  n={n}")
    print(f"\nclear wins minus clear losses against {a.base}, over the settings shown:")
    for ad, w in wins.most_common():
        print(f"  {ad:24s} {w:+d}")


if __name__ == "__main__":
    main()
