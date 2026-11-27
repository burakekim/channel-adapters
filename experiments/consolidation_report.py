#!/usr/bin/env python
"""Tables that put our runs next to Caleb's report (frozen adapters, label fractions, probe head).

    python experiments/consolidation_report.py        # writes results/consolidation_caleb.md

Reads results/C1-* and C2-* (this branch), the overnight frozen runs (O-FR, O-FR5), the repository's fine-tunes
(E2, E4, E10, E11) and lr_choice.json. Caleb's numbers are typed in from his report of 2026-11-26 (his code and result
files are not available). ``CHADAPT_RESULTS`` overrides the results directory.
"""

from __future__ import annotations

import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("CHADAPT_RESULTS", ROOT / "results"))
OUT = RES / "consolidation_caleb.md"
sys.path.insert(0, str(ROOT / "experiments"))
from run import lr_parent  # noqa: E402

R, V = "resnet50", "vit_small_patch16_224"
MODEL_NAME = {R: "ResNet-50", V: "ViT-S/16"}
ADAPTER_NAME = {"rgb-only": "RGB only", "timm-repeat": "timm tiling", "blend-pca": "PCA to 3 channels",
                "blend-pcaw": "PCA to 3 channels, whitened (ours)", "pseudo-rgb-init-rgb": "1x1 conv to 3 channels",
                "mlp-w32-d1": "RGB + per-pixel MLP", "split-stem-extra": "Separate conv for extra bands",
                "split-stem": "Separate conv + RGB conv trained", "spectral-whiten": "spectral-whiten (ours)"}
ADAPTER_NAME_FT = {**ADAPTER_NAME, "split-stem": "Separate conv stem"}
INPUT_NAME = {"native": "All bands", "rgbnir-c": "RGB+NIR", "rgbnir": "RGB+NIR, our order (B02, B03, B04, B08)"}

# --- Caleb's numbers (test accuracy, %), typed from his report ------------------------------------------------------
# Untrained probes, 100% labels, Section 4 tables (refit on the training split): (dataset, model, adapter, input)
CALEB_PROBE = {("sbd", R, "rgb-only", "All bands"): 62.2, ("sbd", V, "rgb-only", "All bands"): 58.5,
               ("sbd", R, "timm-repeat", "All bands"): 60.8, ("sbd", V, "timm-repeat", "All bands"): 60.0,
               ("sbd", R, "timm-repeat", "RGB+NIR"): 62.9, ("sbd", V, "timm-repeat", "RGB+NIR"): 60.9,
               ("sbd", R, "blend-pca", "All bands"): 63.1, ("sbd", V, "blend-pca", "All bands"): 64.6,
               ("sbd", R, "blend-pca", "RGB+NIR"): 63.2, ("sbd", V, "blend-pca", "RGB+NIR"): 63.4,
               ("eurosat", R, "rgb-only", "All bands"): 95.3, ("eurosat", V, "rgb-only", "All bands"): 94.4,
               ("eurosat", R, "timm-repeat", "All bands"): 92.9, ("eurosat", V, "timm-repeat", "All bands"): 92.4,
               ("eurosat", R, "timm-repeat", "RGB+NIR"): 96.2, ("eurosat", V, "timm-repeat", "RGB+NIR"): 94.9,
               ("eurosat", R, "blend-pca", "All bands"): 94.3, ("eurosat", V, "blend-pca", "All bands"): 93.2,
               ("eurosat", R, "blend-pca", "RGB+NIR"): 95.0, ("eurosat", V, "blend-pca", "RGB+NIR"): 94.7}
# Frozen encoder, adapter and head trained jointly, SBD, all bands, 100%: mean ± SD over 3 seeds
CALEB_FROZEN = {("timm-repeat", R): (69.8, 0.7), ("timm-repeat", V): (72.6, 1.0),
                ("pseudo-rgb-init-rgb", R): (68.0, 1.0), ("pseudo-rgb-init-rgb", V): (70.3, 0.3),
                ("mlp-w32-d1", R): (70.4, 0.4), ("mlp-w32-d1", V): (73.5, 2.2),
                ("split-stem-extra", R): (70.7, 1.1), ("split-stem-extra", V): (71.9, 0.2),
                ("split-stem", R): (71.8, 1.2), ("split-stem", V): (73.6, 0.1)}
# Full fine-tuning, SBD, 100% (his table) and 2% (his text; the other fractions are only in his figure)
CALEB_FT = {("rgb-only", R, "All bands", 1.0): (80.1, 0.6), ("rgb-only", V, "All bands", 1.0): (80.4, 0.3),
            ("timm-repeat", R, "All bands", 1.0): (86.9, 0.6), ("timm-repeat", V, "All bands", 1.0): (84.9, 0.3),
            ("timm-repeat", R, "RGB+NIR", 1.0): (83.9, 0.5), ("timm-repeat", V, "RGB+NIR", 1.0): (83.3, 0.4),
            ("split-stem", R, "All bands", 1.0): (87.6, 0.4), ("split-stem", V, "All bands", 1.0): (85.6, 0.6),
            ("split-stem", R, "All bands", 0.02): (62.5, None), ("split-stem", V, "All bands", 0.02): (61.7, None)}
CALEB_BEST_FROZEN_2PCT = {R: 61.5, V: 56.9}
FRACTIONS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def records(*exps):
    for exp in exps:
        for f in sorted((RES / exp).glob("*.json")):
            if f.name.startswith("summary_"):
                continue
            r = json.loads(f.read_text())
            r["_exp"] = exp
            yield r


def short(model):
    return model.split(".")[0]


def ms(v, n=True):
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.1f}†"
    return f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" + (f" (n={len(v)})" if n and len(v) != 3 else "")


def probe_at(r, budget=1.0):
    return [100 * p["test_acc"] for p in r["probe"] if p["budget"] == budget]


def main():
    lines = ["# Consolidation with Caleb's report", "",
             "Our runs under his protocol, next to the numbers in his report of 2026-11-26 (test accuracy, %, "
             "Similar-but-Different unless stated). Generated by `experiments/consolidation_report.py`; Caleb's numbers are "
             "typed in from his report because his code and result files are not available to us. "
             "† marks a single run. Branch `consolidate-caleb`, decisions entry of 2026-11-27.", ""]

    # ---- 1. untrained probes with his head --------------------------------------------------------------------------
    lines += ["## 1. Untrained probes: his head reproduces his numbers, and his RGB+NIR order explains the rest", "",
              "`probe_l2: harness` is his head exactly (geo-eval-harness `LogisticRegression`, raw features, 40 values of C, "
              "refit on the training split). Our earlier RGB+NIR rows used the native band order B02, B03, B04, B08, under which "
              "timm's tiling puts the R kernel on blue; his input is B04, B03, B02, B08 (`rgbnir-c`).", "",
              "| Dataset | Model | Input | Adapter | his head, here | Caleb | C selected |", "|---|---|---|---|---:|---:|---:|"]
    probe_rows = {}
    for r in records("C1-hprobe", "C1-nirc"):
        c = r["config"]
        p = [q for q in r["probe"] if q["budget"] == 1.0][0]
        probe_rows[(c["dataset"], short(c["model"]), c["band_order"], c["adapter"])] = (100 * p["test_acc"], p.get("C"))
    for (ds, m, bo, a), (acc, C) in sorted(probe_rows.items(), key=lambda kv: (kv[0][0] != "sbd", kv[0][1], kv[0][2], kv[0][3])):
        inp = INPUT_NAME[bo]
        cal = CALEB_PROBE.get((ds, m, a, inp if bo != "rgbnir" else "RGB+NIR"))
        cal_s = f"{cal:.1f}" if cal is not None and bo != "rgbnir" else (f"({cal:.1f} in his order)" if cal is not None else "—")
        lines.append(f"| {ds} | {MODEL_NAME[m]} | {inp} | {ADAPTER_NAME.get(a, a)} | {acc:.1f} | {cal_s} | {C:.3g} |")
    lines.append("")

    # ---- 2. frozen joint 100% with his refit -------------------------------------------------------------------------
    lines += ["## 2. Frozen encoder, adapter and head trained jointly, 100% labels, all bands", "",
              "Same adapter training as in his protocol (485 steps, AdamW, 5% warmup, cosine); the head refit after training "
              "uses his head (C1-hfr) or ours (O-FR, O-FR5). Learning rates are the ones selected on validation with our head "
              "(O-LRF, O-LRFb). Mean ± SD over 3 seeds (ours over 5 where available).", "",
              "| Adapter | Model | his refit (ours) | our refit (ours) | Caleb |", "|---|---|---:|---:|---:|"]
    his = collections.defaultdict(list)
    for r in records("C1-hfr"):
        c = r["config"]
        his[(c["adapter"], short(c["model"]))].append(100 * r["test_acc"])
    ours = collections.defaultdict(list)
    for r in records("O-FR", "O-FR5"):
        c = r["config"]
        if c["budget"] == 1.0 and c.get("schedule", "joint") == "joint" and c.get("frozen_steps", 485) == 485 and not c.get("calib_mode") \
                and c.get("band_order", "native") == "native" and not c.get("lf_obj"):
            ours[(c["adapter"], short(c["model"]))].append(100 * r["test_acc"])
    for a in ("timm-repeat", "pseudo-rgb-init-rgb", "mlp-w32-d1", "split-stem-extra", "split-stem"):
        for m in (R, V):
            cal = CALEB_FROZEN.get((a, m))
            lines.append(f"| {ADAPTER_NAME[a]} | {MODEL_NAME[m]} | {ms(his[(a, m)])} | {ms(ours[(a, m)])} | "
                         f"{cal[0]:.1f} ± {cal[1]:.1f} |")
    lines.append("")

    # ---- 3. label fractions ----------------------------------------------------------------------------------------------
    lr_choice = json.loads((RES / "lr_choice.json").read_text())
    ft = collections.defaultdict(list)
    for r in records("E2", "E4", "E10", "E11", "C2-ft", "C2-ft-nir", "C2-ft-nirc"):
        c = r["config"]
        if c["dataset"] != "sbd" or c.get("mode") != "finetune" or "lr_warmup_steps" not in r or c.get("lf_obj") \
                or c.get("extra_steps") or c.get("calib_mode") or c.get("band_dropout") or c.get("epochs"):
            continue
        if c["adapter"] not in ("rgb-only", "timm-repeat", "split-stem", "spectral-whiten"):
            continue
        if abs(c["lr"] - lr_choice[c["model"]][lr_parent(c["adapter"])]) > 1e-12:
            continue
        ft[(c["adapter"], short(c["model"]), c.get("band_order", "native"), c["budget"])].append(100 * r["test_acc"])
    fr = collections.defaultdict(list)
    for r in records("O-FR", "O-FR5", "C2-fr", "R1-base-fr1"):
        c = r["config"]
        if c["dataset"] != "sbd" or c.get("schedule", "joint") != "joint" or c.get("frozen_steps", 485) != 485 or c.get("calib_mode") \
                or c.get("band_order", "native") != "native" or c.get("lf_obj") or c.get("probe_l2", "coarse") != "coarse":
            continue
        fr[(c["adapter"], short(c["model"]), "native", c["budget"])].append(100 * r["test_acc"])

    def table(title, data, adapters, inputs, name, caleb):
        lines.extend([title, "", "| Adapter | Model | Input | " + " | ".join(f"{100 * b:g}%" for b in FRACTIONS) + " |",
                      "|---|---|---|" + "---:|" * len(FRACTIONS)])
        for a in adapters:
            for m in (R, V):
                for bo in inputs:
                    if not any(data.get((a, m, bo, b)) for b in FRACTIONS):
                        continue
                    cells = []
                    for b in FRACTIONS:
                        s = ms(data.get((a, m, bo, b)), n=False)
                        cal = caleb.get((a, m, INPUT_NAME[bo], b)) if caleb else None
                        if cal:
                            s += f" (Caleb {cal[0]:.1f})"
                        cells.append(s)
                    lines.append(f"| {name.get(a, a)} | {MODEL_NAME[m]} | {INPUT_NAME[bo]} | " + " | ".join(cells) + " |")
        lines.append("")

    lines += ["## 3. Label fractions: his ladder (2, 5, 20, 50%) filled in next to ours (1, 10, 100%)", "",
              "Fine-tuning uses his epoch counts at his fractions (162 / 123 / 62 / 32) and ours at ours (200 / 100 / 20); "
              "the frozen protocol keeps 485 adapter steps at every fraction, as in his report. Learning rates are the ones "
              "selected at 100% (he re-selects from 0.1x / 1x / 10x at smaller fractions). 3 seeds at his fractions, 5 at ours "
              "where available; mean ± SD. In brackets, his number where his report states it (his 100% tables; at 2% his text "
              f"gives only the separate conv stem fine-tuned, and the best frozen adapter: {CALEB_BEST_FROZEN_2PCT[R]} / "
              f"{CALEB_BEST_FROZEN_2PCT[V]} for ResNet-50 / ViT-S/16).", ""]
    table("### Full fine-tuning", ft, ("rgb-only", "timm-repeat", "split-stem", "spectral-whiten"), ("native", "rgbnir-c", "rgbnir"),
          ADAPTER_NAME_FT, CALEB_FT)
    table("### Frozen encoder, adapter and head trained jointly (our head for the refit)", fr,
          ("timm-repeat", "mlp-w32-d1", "split-stem-extra", "split-stem", "spectral-whiten"), ("native",), ADAPTER_NAME, None)

    lines += ["## 4. Reading", "",
              "- With his head, RGB only and timm tiling on all bands reproduce his untrained probes within 0.2 points on both "
              "datasets and both models; with our head RGB only on ResNet-50 was 1.5 points low. The head, not the features, "
              "explained that cell. PCA to 3 channels reproduces on ResNet-50 and on EuroSAT (within 1.1) but not on ViT-S/16 "
              "on Similar-but-Different (61.6 vs his 64.6; our whitened PCA gives 63.3), so his PCA is probably standardised "
              "differently from ours (the top three components each scaled to unit variance, as his text says, is our `blend-pcaw`).",
              "- timm tiling on RGB+NIR matches his numbers only in his band order (B04, B03, B02, B08). Our native order puts "
              "timm's R kernel on blue and B kernel on red, which happens to be the better pseudo-colour blend for a frozen "
              "network (Section 1), and also at 2% labels under fine-tuning (Section 3, C2-ft-nir vs C2-ft-nirc).",
              "- The frozen adapters at 100% agree with his table within noise under either refit, except the per-pixel MLP and "
              "the 1x1 conv on ViT-S/16, which stay 2.5 and 4.4 points below his. The refit itself moves cells by up to 1.5 "
              "points. For those two options our selected learning rate sat at the top of the grid (0.1); round 3's R5-lrv "
              "tries 0.3 and 1.0.",
              "- Across his fraction ladder the ordering is the same as at 100% and 10%: spectral-whiten first, then the separate "
              "conv, then timm's tiling; the gap between fine-tuning and the frozen adapters shrinks toward 2% as in his figure.", ""]
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT}: {len(lines)} lines")


if __name__ == "__main__":
    main()
