"""The linear-probe head of Caleb's report: ``geo_eval_harness.linear.LogisticRegression`` (torchgeo/geo-eval-harness,
commit 55ef3c3), re-implemented so our probes and frozen-adapter refits can use exactly his objective.

Differences from our own head (``train.fit_logreg`` + ``overnight.select_logreg``):

* no feature standardisation (the harness fits on the raw embeddings);
* objective ``mean CE + 0.5 / (C n) * ||W||^2`` with the bias unpenalised, so the penalty is quoted as C, not l2;
* L-BFGS with ``max_iter=1000``, ``history_size=10``, ``tolerance_grad=1e-7``, ``tolerance_change=1e-5``
  (``tol * 0.1`` with the harness default ``tol=1e-4``); ours uses 300 iterations, history 20 and 1e-9;
* the grid is ``C_GRID``: 40 values from 1e-6 to 1e4 (the harness defaults ``c_log10_start/stop/count``).

Selection by validation accuracy and the refit on the training subset only follow his report (Sections 4-6);
his Section 2 table refits on train + val, which we do not reproduce.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

C_GRID = tuple(float(c) for c in np.logspace(-6, 4, 40))


def fit_harness(x: torch.Tensor, y: torch.Tensor, n_classes: int, C: float, max_iter: int = 1000, tol: float = 1e-4):
    """Fit the harness objective on raw features; returns ``(w, b)`` with ``w`` of shape (features, classes)."""
    n = x.shape[0]
    w = torch.zeros(x.shape[1], n_classes, device=x.device, requires_grad=True)
    b = torch.zeros(n_classes, device=x.device, requires_grad=True)
    reg = 0.5 * (1.0 / C) / float(n)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=10, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=tol * 0.1)

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(x @ w + b, y) + reg * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def select_harness(ftr, ytr, fva, yva, fte, yte, n_classes, grid=C_GRID) -> dict:
    """Pick C on validation accuracy, score on test. Same return shape as ``overnight.select_logreg`` (``mu`` = 0 and
    ``sd`` = 1 because the harness does not standardise), plus ``C``; ``l2`` is the equivalent penalty in our units."""
    best = None
    n = ftr.shape[0]
    for C in grid:
        w, b = fit_harness(ftr, ytr, n_classes, C)
        va = ((fva @ w + b).argmax(1) == yva).float().mean().item()
        if best is None or va > best["val_acc"]:
            te = ((fte @ w + b).argmax(1) == yte).float().mean().item()
            best = {"val_acc": va, "test_acc": te, "C": C, "l2": 1.0 / (C * n), "w": w, "b": b,
                    "mu": torch.zeros(1, ftr.shape[1], device=ftr.device), "sd": torch.ones(1, ftr.shape[1], device=ftr.device)}
    return best
