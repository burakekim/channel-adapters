"""The probe head of Caleb's report (geo-eval-harness LogisticRegression) and the merged label-fraction ladder."""

import numpy as np
import torch

from channel_adapters.harness_head import C_GRID, fit_harness, select_harness
from channel_adapters.train import EPOCHS_FOR_BUDGET, RunConfig


def _blobs(n=300, d=8, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % k
    centres = torch.randn(k, d, generator=g) * 3
    x = centres[y] + torch.randn(n, d, generator=g)
    return x, y


def test_c_grid_is_the_harness_default():
    assert len(C_GRID) == 40
    assert np.isclose(C_GRID[0], 1e-6) and np.isclose(C_GRID[-1], 1e4)


def test_fit_separates_blobs_and_strong_penalty_shrinks_weights():
    x, y = _blobs()
    w, b = fit_harness(x, y, 3, C=1.0)
    assert ((x @ w + b).argmax(1) == y).float().mean() > 0.95
    w_small, _ = fit_harness(x, y, 3, C=1e-6)
    assert w_small.abs().max() < 1e-2 * w.abs().max()


def test_objective_matches_the_harness_scaling():
    # the penalty is 0.5 / (C n) * ||W||^2 on the mean cross-entropy: the optimum of the harness objective is a
    # stationary point of our closure, so the gradient of that objective at (w, b) is ~0
    x, y = _blobs(n=120, d=4)
    C = 0.3
    w, b = fit_harness(x, y, 3, C=C)
    w = w.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(x @ w + b, y) + 0.5 / (C * len(y)) * (w * w).sum()
    loss.backward()
    assert w.grad.abs().max() < 2e-3 and b.grad.abs().max() < 2e-3   # L-BFGS stops at tolerance_change 1e-5


def test_select_returns_head_compatible_fit():
    x, y = _blobs(n=240)
    tr, va, te = slice(0, 120), slice(120, 180), slice(180, 240)
    fit = select_harness(x[tr], y[tr], x[va], y[va], x[te], y[te], 3, grid=(1e-3, 1.0, 1e3))
    assert fit["C"] in (1e-3, 1.0, 1e3) and np.isclose(fit["l2"], 1 / (fit["C"] * 120))
    assert torch.all(fit["mu"] == 0) and torch.all(fit["sd"] == 1)   # no standardisation, so set_head_from_logreg is exact
    assert 0 <= fit["test_acc"] <= 1


def test_fraction_ladder_merges_both_studies():
    assert EPOCHS_FOR_BUDGET == {1.0: 20, 0.5: 32, 0.2: 62, 0.1: 100, 0.05: 123, 0.02: 162, 0.01: 200}


def test_run_id_marks_the_head_for_probes_and_frozen_refits():
    base = dict(dataset="sbd", model="resnet50.a1_in1k", adapter="timm-repeat", lr=1e-3)
    assert "l2harness" in RunConfig(**base, mode="frozen", probe_l2="harness").run_id()
    assert "l2harness" in RunConfig(**base, mode="probe", probe_l2="harness").run_id()
    assert "l2" not in RunConfig(**base, mode="frozen").run_id().split("_frozen_")[1]   # existing frozen ids unchanged
