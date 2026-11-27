#!/usr/bin/env python
"""Search over pseudo-colour groupings for the frozen network (overnight study, A2).

A grouping assigns every band to one of the three input channels of the untouched RGB
network; channel c is the mean of its bands (timm's tiling is the grouping b -> b mod 3,
scaled by 3/N instead of 1/|group|). Every candidate is scored by a linear probe on the
frozen features at 100% labels, with the penalty chosen on validation. The search uses
validation accuracy only: random candidates, then greedy coordinate moves (one band to
another channel) from the best and from the worst candidate, towards better and worse
groupings respectively. Each evaluation is written to results/O-A2/ as JSON.

    python experiments/grouping_search.py --model resnet50.a1_in1k
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from channel_adapters.adapters import adapt_model  # noqa: E402
from channel_adapters.adapters_overnight import PHYS_GROUPS, tiling_code  # noqa: E402
from channel_adapters.data import load_dataset  # noqa: E402
from channel_adapters.models import build_model  # noqa: E402
from channel_adapters.overnight import select_logreg  # noqa: E402
from channel_adapters.train import calibration, features, git_sha, prepare, set_seed  # noqa: E402

SEARCH_L2 = (1e-4, 1e-3, 1e-2, 1e-1)


def valid(code: str) -> bool:
    return all(str(c) in code for c in range(3))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", default="sbd")
    p.add_argument("--n-random", type=int, default=40)
    p.add_argument("--passes", type=int, default=2, help="greedy sweeps over the bands")
    p.add_argument("--img-size", type=int, default=128)
    a = p.parse_args()
    device = torch.device("cuda")
    set_seed(0)
    ds = load_dataset(a.dataset)
    order = list(range(ds.n_bands))
    splits, rgb, stats = prepare(ds, order, device)
    calib = calibration(splits["train"], stats, a.img_size)
    out_dir = ROOT / "results" / "O-A2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    for f in out_dir.glob("*.json"):
        r = json.loads(f.read_text())
        if r["config"]["model"] == a.model and r["config"]["dataset"] == a.dataset:
            cache[r["code"]] = r

    def score(code: str, origin: str) -> float:
        if code in cache:
            return cache[code]["val_acc"]
        t0 = time.time()
        model = build_model(a.model, num_classes=len(ds.classes), img_size=a.img_size)
        adapt_model(model, f"blend-group:{code}", ds.n_bands, rgb, bands=list(ds.bands), calib=calib)
        model.to(device)
        f = {k: torch.from_numpy(features(model, v, a.img_size)).to(device) for k, v in splits.items()}
        fit = select_logreg(f["train"], splits["train"].y, f["val"], splits["val"].y, f["test"], splits["test"].y,
                            len(ds.classes), grid=SEARCH_L2)
        rec = {"config": {"dataset": a.dataset, "model": a.model, "adapter": f"blend-group:{code}", "seed": 0,
                          "budget": 1.0, "mode": "probe", "l2_grid": list(SEARCH_L2), "img_size": a.img_size},
               "code": code, "groups": {"RGB"[c]: [ds.bands[b] for b in range(ds.n_bands) if int(code[b]) == c] for c in range(3)},
               "origin": origin, "val_acc": fit["val_acc"], "test_acc": fit["test_acc"], "l2": fit["l2"],
               "git_sha": git_sha(), "device": torch.cuda.get_device_name(0), "wall_time_s": time.time() - t0}
        name = f"{a.dataset}_{a.model.split('.')[0]}_{code}.json"
        (out_dir / name).write_text(json.dumps(rec, indent=1))
        cache[code] = rec
        print(f"{origin:10s} {code} val {fit['val_acc']:.4f} test {fit['test_acc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        return fit["val_acc"]

    n = ds.n_bands
    # structured candidates: timm's assignment, the physically motivated groups in all six orders, RGB-nearest
    score(tiling_code(n), "tiling")
    import itertools
    for perm in itertools.permutations("vns"):
        code = ["0"] * n
        for c, g in enumerate(perm):
            for b in PHYS_GROUPS[g]:
                if b in ds.bands:
                    code[ds.bands.index(b)] = str(c)
        if valid("".join(code)):
            score("".join(code), "phys-" + "".join(perm))
    rng = random.Random(0)
    while sum(1 for r in cache.values() if r["origin"] == "random") < a.n_random:
        code = "".join(rng.choice("012") for _ in range(n))
        if valid(code) and code not in cache:
            score(code, "random")

    def greedy(start: str, sign: int, label: str) -> str:
        cur, cur_v = start, sign * score(start, label)
        improved, passes = True, 0
        while improved and passes < a.passes:
            improved, passes = False, passes + 1
            for b in range(n):
                for c in "012":
                    if c == cur[b]:
                        continue
                    cand = cur[:b] + c + cur[b + 1:]
                    if not valid(cand):
                        continue
                    v = sign * score(cand, label)
                    if v > cur_v + 1e-9:
                        cur, cur_v, improved = cand, v, True
        return cur

    ranked = sorted(cache.values(), key=lambda r: r["val_acc"])
    best = greedy(ranked[-1]["code"], +1, "greedy-up")
    worst = greedy(ranked[0]["code"], -1, "greedy-down")
    summary = {"model": a.model, "best": cache[best], "worst": cache[worst], "n_evaluated": len(cache)}
    (out_dir / f"summary_{a.dataset}_{a.model.split('.')[0]}.json").write_text(json.dumps(summary, indent=1))
    print("best", best, cache[best]["val_acc"], "worst", worst, cache[worst]["val_acc"])


if __name__ == "__main__":
    main()
