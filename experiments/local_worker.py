#!/usr/bin/env python
"""Run the unfinished runs of several experiments here, from the end of each grid (Slurm arrays start
at the beginning), claiming each run first so a Slurm task never repeats it.

    python experiments/local_worker.py O-C2 O-E1n ...
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import RESULTS, claim, done, expand, run  # noqa: E402


def main() -> None:
    owner = f"local-{os.getpid()}"
    for exp in sys.argv[1:]:
        for cfg in reversed(expand(exp)):
            if done(cfg) or not claim(cfg, owner):
                continue
            try:
                rec = run(cfg, RESULTS)
                print(exp, cfg.run_id(), round(rec.get("test_acc", 0) or 0, 4), round(rec["wall_time_s"]), flush=True)
            except Exception:
                print("FAILED", exp, cfg.run_id(), flush=True)
                traceback.print_exc()


if __name__ == "__main__":
    main()
