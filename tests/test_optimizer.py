"""Unit tests for revenue waterfall, block-bootstrap ROAS CIs, and SLSQP optimizer."""

import numpy as np
import pytest

from src.model import MEDIA_COLS, load_data, tune_mmm_hyperparameters
from src.optimizer import (
    compute_channel_roas_bootstrap,
    compute_response_curves,
    compute_revenue_waterfall,
    optimize_budget,
)


@pytest.fixture(scope="module")
def fitted_mmm():
    df = load_data("data/dt_simulated_weekly.csv")
    results = tune_mmm_hyperparameters(df, train_size=166, n_trials=20, seed=42)
    return df, results


def test_revenue_waterfall_sums_to_100_percent(fitted_mmm):
    df, results = fitted_mmm
    wf = compute_revenue_waterfall(df, results)
    assert len(wf) == 2 + len(MEDIA_COLS)
    assert wf["Share (%)"].sum() == pytest.approx(100.0, abs=1e-6)


def test_bootstrap_roas_ci_ordering(fitted_mmm):
    df, results = fitted_mmm
    roas_df = compute_channel_roas_bootstrap(df, results, n_boot=30, seed=42)
    assert len(roas_df) == len(MEDIA_COLS)
    assert np.all(roas_df["CI_Lower_95"] <= roas_df["CI_Upper_95"])
    assert np.all(roas_df["ROAS"] >= 0.0)


def test_slsqp_optimizer_respects_budget_and_bounds(fitted_mmm):
    df, results = fitted_mmm
    hist_mean = df[MEDIA_COLS].mean().to_numpy(dtype=np.float64)
    total_budget = float(np.sum(hist_mean))
    bounds = [(0.5 * s, 1.5 * s) for s in hist_mean]

    opt = optimize_budget(
        results,
        total_budget=total_budget,
        bounds=bounds,
        historical_spend=hist_mean,
    )
    opt_vec = np.array([opt["optimal_spend"][ch] for ch in MEDIA_COLS])

    assert opt["success"]
    assert np.sum(opt_vec) == pytest.approx(total_budget, rel=1e-4)
    for val, (lo, hi) in zip(opt_vec, bounds):
        assert lo - 1e-4 <= val <= hi + 1e-4
    assert opt["optimal_revenue"] >= opt["historical_revenue"] - 1e-6


def test_response_curves_shape(fitted_mmm):
    df, results = fitted_mmm
    curves = compute_response_curves(df, results, n_points=50)
    assert set(curves.keys()) == set(MEDIA_COLS)
    for ch in MEDIA_COLS:
        assert len(curves[ch]["spend"]) == 50
        assert len(curves[ch]["response"]) == 50
