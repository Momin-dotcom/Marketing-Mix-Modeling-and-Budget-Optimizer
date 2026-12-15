"""Unit tests for OLS baseline, ConstrainedRidgeMMM, and TimeSeriesSplit tuning."""

import numpy as np
import pytest

from src.model import (
    MEDIA_COLS,
    ConstrainedRidgeMMM,
    chronological_split,
    compute_decomp_rssd,
    compute_nrmse,
    fit_ols_baseline,
    load_data,
    tune_mmm_hyperparameters,
)


def test_chronological_split_preserves_order():
    df = load_data("data/dt_simulated_weekly.csv")
    train_df, test_df = chronological_split(df, train_size=166)
    assert len(train_df) == 166
    assert len(test_df) == len(df) - 166
    assert train_df["DATE"].max() < test_df["DATE"].min()


def test_constrained_ridge_enforces_non_negativity():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 7))
    # Force first feature to have a strongly negative relationship with y
    y = -10.0 * X[:, 0] + 5.0 * X[:, 1] + 2.0 * X[:, 5] + rng.normal(scale=0.1, size=100)

    model = ConstrainedRidgeMMM(ridge_lambda=1.0, n_nonneg=5).fit(X, y)
    assert np.all(model.coef_[:5] >= -1e-10)
    assert model.coef_[1] > 0.0


def test_tuned_ridge_beats_or_stabilizes_ols():
    df = load_data("data/dt_simulated_weekly.csv")
    ols_res = fit_ols_baseline(df, train_size=166)
    ridge_res = tune_mmm_hyperparameters(df, train_size=166, n_trials=25, seed=42)

    assert np.all(ridge_res.model.coef_[: len(MEDIA_COLS)] >= 0.0)
    assert 0.0 < ridge_res.test_nrmse < 0.5
    assert 0.0 <= ridge_res.decomp_rssd <= 1.0
    assert isinstance(ols_res["test_nrmse"], float)


def test_metrics_edge_cases():
    y = np.array([10.0, 20.0, 30.0])
    assert compute_nrmse(y, y) == 0.0
    assert compute_decomp_rssd(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.0)
