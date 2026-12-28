#!/usr/bin/env python
"""Search over 3-band composites for the frozen network (overnight study, own follow-up to A2/B1).

Same protocol as grouping_search.py, but a candidate selects three distinct bands and shows them as
R, G, B (no blending): random candidates, then greedy single-slot moves from the best by validation.
Results go to results/O-CS/.

----- grouping_search.py docstring, for the protocol -----
Search over pseudo-colour groupings for the frozen network (overnight study, A2).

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
    out_dir = ROOT / "results" / "O-CS"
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
        adapt_model(model, f"blend-sel:{code}", ds.n_bands, rgb, bands=list(ds.bands), calib=calib)
        model.to(device)
        f = {k: torch.from_numpy(features(model, v, a.img_size)).to(device) for k, v in splits.items()}
        fit = select_logreg(f["train"], splits["train"].y, f["val"], splits["val"].y, f["test"], splits["test"].y,
                            len(ds.classes), grid=SEARCH_L2)
        rec = {"config": {"dataset": a.dataset, "model": a.model, "adapter": f"blend-sel:{code}", "seed": 0,
                          "budget": 1.0, "mode": "probe", "l2_grid": list(SEARCH_L2), "img_size": a.img_size},
               "code": code, "composite": [ds.bands[int(b)] for b in code.split("-")],
               "origin": origin, "val_acc": fit["val_acc"], "test_acc": fit["test_acc"], "l2": fit["l2"],
               "git_sha": git_sha(), "device": torch.cuda.get_device_name(0), "wall_time_s": time.time() - t0}
        name = f"{a.dataset}_{a.model.split('.')[0]}_sel{code}.json"
        (out_dir / name).write_text(json.dumps(rec, indent=1))
        cache[code] = rec
        print(f"{origin:10s} {code} val {fit['val_acc']:.4f} test {fit['test_acc']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        return fit["val_acc"]

    n = ds.n_bands
    pos = {b: i for i, b in enumerate(ds.bands)}
    for name, trip in (("natural", ("B04", "B03", "B02")), ("cir", ("B08", "B04", "B03")), ("swirc", ("B12", "B8A", "B04")),
                       ("agri", ("B11", "B08", "B02")), ("rededge", ("B07", "B06", "B05"))):
        score("-".join(str(pos[b]) for b in trip), name)
    rng = random.Random(0)
    while sum(1 for r in cache.values() if r["origin"] == "random") < a.n_random:
        code = "-".join(map(str, rng.sample(range(n), 3)))
        if code not in cache:
            score(code, "random")

    def greedy(start: str) -> str:
        cur, cur_v = start, score(start, "greedy-up")
        improved, passes = True, 0
        while improved and passes < a.passes:
            improved, passes = False, passes + 1
            for slot in range(3):
                for b in range(n):
                    trip = [int(v) for v in cur.split("-")]
                    if b in trip:
                        continue
                    trip[slot] = b
                    cand = "-".join(map(str, trip))
                    v = score(cand, "greedy-up")
                    if v > cur_v + 1e-9:
                        cur, cur_v, improved = cand, v, True
        return cur

    best = greedy(max(cache.values(), key=lambda r: r["val_acc"])["code"])
    top = sorted(cache.values(), key=lambda r: -r["val_acc"])[:6]
    summary = {"model": a.model, "best": cache[best], "top6_by_val": [r["code"] for r in top], "n_evaluated": len(cache)}
    (out_dir / f"summary_{a.dataset}_{a.model.split('.')[0]}.json").write_text(json.dumps(summary, indent=1))
    print("best", best, cache[best]["val_acc"])


if __name__ == "__main__":
    main()
