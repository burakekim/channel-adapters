#!/usr/bin/env python
"""Expand an experiment grid and run one, all, or a slurm array of its runs.

    python experiments/run.py --exp E1 --list          # show the runs
    python experiments/run.py --exp E1 --index 3       # run one (used by slurm)
    python experiments/run.py --exp E1 --all           # run all sequentially here
    python experiments/run.py --exp E1 --slurm         # submit as a job array
    python experiments/run.py --pick-lr                # write results/lr_choice.json from E1

Runs whose JSON already exists in results/<exp>/ are skipped, so a partially
finished experiment can be resubmitted.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from channel_adapters.train import RunConfig, run  # noqa: E402

CONFIGS = ROOT / "experiments" / "configs" / "experiments.yaml"
RESULTS = ROOT / "results"
LR_CHOICE = RESULTS / "lr_choice.json"
GRID_KEYS = ("dataset", "model", "adapter", "band_order", "budget", "seed", "lr", "mode")
OPTIONAL_GRID_KEYS = ("calib_mode", "schedule", "frozen_steps", "lf_obj", "lf_lr", "lf_steps", "lf_rgb_only", "extra_steps",
                      "lf_pool")


# Options of the second study have no E1 sweep of their own: they inherit the learning rate
# selected for the option they modify (an optional `lr_mult` list in a block scales it).
LR_PARENT = {
    "split-stem-1conv": "split-stem", "rgb-exact-tiled": "timm-repeat", "rgb-scaled-zero": "split-stem",
    "wavelength-eps0.03": "split-stem", "wavelength-eps0.1": "split-stem", "spectral-residual": "split-stem",
    "spectral-residual-eps0": "split-stem", "spectral-residual-unit": "split-stem", "spectral-whiten": "split-stem",
    "act-matched-timm": "timm-repeat", "act-matched-wavelength": "wavelength-init",
    "index-stem": "split-stem", "log-timm": "timm-repeat", "log-split-stem": "split-stem",
    "composite-stem": "split-stem", "composite-stem-g0.1": "split-stem",
}


def load_lr_choice() -> dict:
    if not LR_CHOICE.exists():
        raise SystemExit("results/lr_choice.json missing: run E1, then `run.py --pick-lr`")
    return json.loads(LR_CHOICE.read_text())


# Overnight options inherit like the second study's.
LR_PARENT.update({
    "split-stem-extra": "split-stem", "split-mlp": "split-stem", "split-gate": "split-stem", "split-rand0.1": "split-stem",
    "split-tile-a0.01": "split-stem", "split-tile-a0.1": "split-stem", "split-tile-a1": "split-stem",
    "vit-extra-tokens": "split-stem", "late-fusion": "split-stem", "spectral-whiten-fold": "split-stem",
    "spectral-whiten-rev": "split-stem", "spectral-whiten-rand0": "split-stem", "spectral-whiten-rand1": "split-stem",
    "spectral-zca": "split-stem",
})
SELECT_KEYS = ("dataset", "model", "adapter", "band_order", "mode", "schedule", "frozen_steps", "calib_mode")


def lr_parent(adapter: str) -> str:
    if adapter.startswith("mv-"):
        return "timm-repeat"
    if adapter in LR_PARENT:
        return LR_PARENT[adapter]
    if adapter.startswith("mlp-"):
        return "rgb-only"
    if adapter.startswith(("pseudo-rgb-init-",)):
        return "pseudo-rgb"
    if adapter.startswith("grouptile-"):
        return "timm-repeat"
    return adapter


_SWEEPS: dict = {}


def _sweep_records(sweep: str) -> list:
    """Records of one sweep experiment, or of several joined by '+'."""
    if sweep not in _SWEEPS:
        _SWEEPS[sweep] = [json.loads(f.read_text()) for s in sweep.split("+") for f in (RESULTS / s).glob("*.json")]
    return _SWEEPS[sweep]


def selected_lr(sweep: str, kw: dict) -> float | None:
    """Learning rate with the best validation accuracy among the runs of ``sweep`` that match
    ``kw`` on SELECT_KEYS (validation only; test accuracy is never looked at)."""
    best = None
    for r in _sweep_records(sweep):
        c = r["config"]
        if any(c.get(k) != kw.get(k, RunConfig.__dataclass_fields__[k].default) for k in SELECT_KEYS):
            continue
        if r.get("diverged") or "val_acc" not in r:
            continue
        if best is None or r["val_acc"] > best[1]:
            best = (c["lr"], r["val_acc"])
    return None if best is None else best[0]


def expand(exp: str) -> list[RunConfig]:
    spec = yaml.safe_load(CONFIGS.read_text())
    common, block = spec.get("common", {}), spec[exp]
    sweep = block["lr"][len("from:"):] if isinstance(block.get("lr"), str) and block["lr"].startswith("from:") else None
    if sweep:
        block = {**block, "lr": [None]}
    from_e1 = block.get("lr") == "from_E1"
    lists = {k: (block[k] if isinstance(block[k], list) else [block[k]]) for k in GRID_KEYS if k != "lr" or not from_e1}
    # optional grid axes, expanded only when a block lists them (so older grids keep their indices)
    extra_axes = [k for k in OPTIONAL_GRID_KEYS if isinstance(block.get(k), list)]
    for k in extra_axes:
        lists[k] = block[k]
    if from_e1:
        lists["lr"] = [None]
    lr_choice = load_lr_choice() if from_e1 else None
    runs = []
    mults = block.get("lr_mult", [1.0])
    axes = list(GRID_KEYS) + extra_axes
    for values in itertools.product(*(lists[k] for k in axes)):
        kw = dict(zip(axes, values))
        kw.update({k: tuple(v) if isinstance(v, list) else v for k, v in common.items()})
        kw.update({k: v for k, v in block.items() if k not in axes and k not in ("lr", "lr_mult", "select_as")})  # a block may override common
        kw = {k: tuple(v) if isinstance(v, list) else v for k, v in kw.items()}
        if sweep:
            lr = selected_lr(sweep, {**kw, **block.get("select_as", {})})
            if lr is None:
                print(f"# no learning rate selected in {sweep} for {kw['model']} {kw['adapter']} {kw['band_order']} {kw['mode']}; skipped",
                      file=sys.stderr)
                continue
            runs.append(RunConfig(exp=exp, **{**kw, "lr": lr}))
            continue
        if kw["lr"] is not None:
            runs.append(RunConfig(exp=exp, **kw))
            continue
        base = lr_choice[kw["model"]][lr_parent(kw["adapter"])]
        for m in mults:
            runs.append(RunConfig(exp=exp, **{**kw, "lr": float(f"{base * m:.3g}")}))
    return runs


def done(cfg: RunConfig) -> bool:
    return (RESULTS / cfg.exp / f"{cfg.run_id()}.json").exists()


def claim(cfg: RunConfig, owner: str, max_age_s: float = 5400) -> bool:
    """Atomically claim a run so that two workers (Slurm arrays on different queues, the local worker)
    never run it twice. A claim older than ``max_age_s`` or held by the same owner (a requeued task)
    is taken over."""
    import time as _t
    d = RESULTS / cfg.exp / ".claims"
    d.mkdir(parents=True, exist_ok=True)
    f = d / cfg.run_id()
    try:
        fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, owner.encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            held, age = f.read_text(), _t.time() - f.stat().st_mtime
        except FileNotFoundError:
            return claim(cfg, owner, max_age_s)
        if held == owner or age > max_age_s or not holder_alive(held):
            f.write_text(owner)
            return True
        return False


def holder_alive(held: str) -> bool:
    """Whether the Slurm task that holds a claim is still queued or running (preempted tasks that were not
    requeued leave their claims behind). Local claims count as alive until they age out."""
    if not held.startswith("slurm-"):
        return True
    job = held[len("slurm-"):]
    try:
        out = subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return True
    return bool(out.strip())


def pick_lr() -> None:
    choice: dict[str, dict[str, float]] = {}
    for f in list((RESULTS / "E1").glob("*.json")) + list((RESULTS / "E1b").glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        if r.get("diverged"):
            continue
        cur = choice.setdefault(c["model"], {}).get(c["adapter"])
        if cur is None or r["val_acc"] > cur[1]:
            choice[c["model"]][c["adapter"]] = (c["lr"], r["val_acc"])
    out = {m: {a: lr for a, (lr, _) in d.items()} for m, d in choice.items()}
    LR_CHOICE.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


SLURM = """#!/bin/bash
#SBATCH --job-name=chadapt-{exp}
#SBATCH --partition={partition}
#SBATCH --account={account}
#SBATCH --qos={qos}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem={mem}
#SBATCH --time=04:00:00
#SBATCH --array=0-{last}%{max_parallel}
#SBATCH --output={logdir}/%A_%a.out
cd {root}
export CHADAPT_DATA={data}
{python} experiments/run.py --exp {exp} --index $SLURM_ARRAY_TASK_ID {force} {budgets}
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp")
    p.add_argument("--list", action="store_true")
    p.add_argument("--index", type=int)
    p.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true", help="rerun even if the result file exists (replaces it)")
    p.add_argument("--slurm", action="store_true")
    p.add_argument("--partition", default="vision-beery-l40s")
    p.add_argument("--account", default="vision-beery")
    p.add_argument("--qos", default="vision-beery-main")
    p.add_argument("--max-parallel", type=int, default=16)
    p.add_argument("--mem", default="48G")
    p.add_argument("--after", help="with --slurm: start only after these Slurm jobs end (comma-separated ids)")
    p.add_argument("--pick-lr", action="store_true")
    p.add_argument("--only-todo", action="store_true", help="with --slurm: submit only runs without results")
    p.add_argument("--budgets", type=float, nargs="*", help="restrict to these label budgets")
    a = p.parse_args()

    if a.pick_lr:
        pick_lr()
        return
    runs = expand(a.exp)
    if a.budgets:
        runs = [r for r in runs if r.budget in a.budgets]
        if not (a.list or a.all or a.slurm or a.index is not None):
            raise SystemExit("--budgets needs --list, --all, --slurm or --index")
    if a.list:
        for i, r in enumerate(runs):
            print(i, "done" if done(r) else "todo", r.run_id())
        print(len(runs), "runs,", sum(done(r) for r in runs), "done")
    elif a.index is not None:
        cfg = runs[a.index]  # with --budgets the index refers to the filtered list
        if done(cfg) and not a.force:
            print("skip", cfg.run_id())
            return
        owner = f"slurm-{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'local'))}_{a.index}"
        if not a.force and not claim(cfg, owner):
            print("claimed elsewhere, skip", cfg.run_id())
            return
        rec = run(cfg, RESULTS)
        print(cfg.run_id(), {k: rec.get(k) for k in ("test_acc", "val_acc", "train_time_s")})
    elif a.all:
        for cfg in runs:
            if a.force or not done(cfg):
                rec = run(cfg, RESULTS)
                print(cfg.run_id(), {k: rec.get(k) for k in ("test_acc", "val_acc", "train_time_s")}, flush=True)
    elif a.slurm:
        logdir = ROOT / "slurm_logs"
        logdir.mkdir(exist_ok=True)
        script = SLURM.format(budgets=('--budgets ' + ' '.join(map(str, a.budgets))) if a.budgets else '', force='--force' if a.force else '', exp=a.exp, partition=a.partition, account=a.account, qos=a.qos, last=len(runs) - 1, max_parallel=a.max_parallel, mem=a.mem,
                              logdir=logdir, root=ROOT, python=sys.executable,
                              data=os.environ.get("CHADAPT_DATA", Path.home() / ".cache" / "channel-adapters"))
        path = logdir / f"{a.exp}.sbatch"
        if a.only_todo:
            todo = [str(i) for i, r in enumerate(runs) if not done(r)]
            if not todo:
                print("nothing to do"); return
            script = script.replace(f"#SBATCH --array=0-{len(runs) - 1}%", "#SBATCH --array=" + ",".join(todo) + "%")
        if a.after:
            script = script.replace("#SBATCH --gres=gpu:1", "#SBATCH --gres=gpu:1\n#SBATCH --dependency=afterany:" + a.after.replace(",", ":"))
        path.write_text(script)
        print(subprocess.check_output(["sbatch", str(path)], text=True))


if __name__ == "__main__":
    main()
