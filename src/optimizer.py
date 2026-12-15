"""Revenue waterfall decomposition, block-bootstrap ROAS CIs, and SLSQP budget optimizer."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.model import (
    MEDIA_COLS,
    TARGET_COL,
    ConstrainedRidgeMMM,
    ModelResults,
    build_feature_matrix,
)
from src.transforms import hill_saturation


def compute_revenue_waterfall(
    df: pd.DataFrame,
    results: ModelResults,
    fourier_order: int = 2,
    train_size: int = 166,
) -> pd.DataFrame:
    """Decompose total predicted revenue into Baseline, External, and Paid Media drivers."""
    X, names, _ = build_feature_matrix(
        df,
        media_params=results.media_params,
        fourier_order=fourier_order,
        train_size=train_size,
    )
    coef = results.model.coef_
    intercept_total = float(results.model.intercept_ * len(df))
    feature_totals = np.sum(X * coef, axis=0)
    contrib_by_name = dict(zip(names, feature_totals))

    baseline_names = [
        n for n in names if n == "trend" or n.startswith("sin_") or n.startswith("cos_")
    ]
    external_names = [
        n for n in names if n not in MEDIA_COLS and n not in baseline_names
    ]

    rows: List[Dict[str, object]] = [
        {
            "Component": "Baseline (Intercept + Trend + Seasonality)",
            "Category": "Baseline",
            "Revenue": intercept_total + sum(contrib_by_name[n] for n in baseline_names),
        },
        {
            "Component": "External & Controls",
            "Category": "External",
            "Revenue": sum(contrib_by_name[n] for n in external_names),
        },
    ]

    for ch in MEDIA_COLS:
        rows.append(
            {
                "Component": ch,
                "Category": "Paid Media",
                "Revenue": float(contrib_by_name[ch]),
            }
        )

    waterfall = pd.DataFrame(rows)
    total_rev = float(waterfall["Revenue"].sum())
    waterfall["Share (%)"] = (
        (waterfall["Revenue"] / total_rev * 100.0) if total_rev != 0 else 0.0
    )
    return waterfall


def compute_channel_roas_bootstrap(
    df: pd.DataFrame,
    results: ModelResults,
    n_boot: int = 500,
    block_size: int = 8,
    fourier_order: int = 2,
    train_size: int = 166,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute point-estimate channel ROAS and 95% CIs via moving-block bootstrap."""
    X_full, _, _ = build_feature_matrix(
        df,
        media_params=results.media_params,
        fourier_order=fourier_order,
        train_size=train_size,
    )
    y_full = df[TARGET_COL].to_numpy(dtype=np.float64)

    X_train = X_full[:train_size]
    y_train = y_full[:train_size]
    spend_full = df[MEDIA_COLS].sum().to_numpy(dtype=np.float64)

    # Point estimates across full dataset
    point_contribs = np.sum(
        X_full[:, : len(MEDIA_COLS)] * results.model.coef_[: len(MEDIA_COLS)], axis=0
    )
    point_roas = np.where(spend_full > 0, point_contribs / spend_full, 0.0)

    # Moving-block bootstrap on training set
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(train_size / block_size))
    max_start = max(1, train_size - block_size + 1)
    boot_roas = np.zeros((n_boot, len(MEDIA_COLS)), dtype=np.float64)

    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:train_size]
        m_boot = ConstrainedRidgeMMM(
            ridge_lambda=results.ridge_lambda, n_nonneg=len(MEDIA_COLS)
        )
        m_boot.fit(X_train[idx], y_train[idx])
        boot_contribs = np.sum(
            X_full[:, : len(MEDIA_COLS)] * m_boot.coef_[: len(MEDIA_COLS)], axis=0
        )
        boot_roas[b] = np.where(spend_full > 0, boot_contribs / spend_full, 0.0)

    ci_low = np.percentile(boot_roas, 2.5, axis=0)
    ci_high = np.percentile(boot_roas, 97.5, axis=0)

    return pd.DataFrame(
        {
            "Channel": MEDIA_COLS,
            "Total Spend": spend_full,
            "Attributed Revenue": point_contribs,
            "ROAS": point_roas,
            "CI_Lower_95": ci_low,
            "CI_Upper_95": ci_high,
        }
    )


def compute_response_curves(
    df: pd.DataFrame, results: ModelResults, n_points: int = 100
) -> Dict[str, Dict[str, object]]:
    """Generate Hill saturation response curves and historical mean markers per channel."""
    curves: Dict[str, Dict[str, object]] = {}
    for i, ch in enumerate(MEDIA_COLS):
        beta = float(results.model.coef_[i])
        p = results.media_params[ch]
        mean_spend = float(df[ch].mean())
        max_spend = float(df[ch].max())
        grid = np.linspace(0.0, max(max_spend * 1.5, mean_spend * 2.5, 1.0), n_points)
        response = beta * hill_saturation(grid, alpha=p.alpha, gamma=p.gamma)
        mean_response = float(
            beta * hill_saturation(np.array([mean_spend]), alpha=p.alpha, gamma=p.gamma)[0]
        )
        curves[ch] = {
            "spend": grid,
            "response": response,
            "mean_spend": mean_spend,
            "mean_response": mean_response,
            "beta": beta,
            "alpha": p.alpha,
            "gamma": p.gamma,
        }
    return curves


def optimize_budget(
    results: ModelResults,
    total_budget: float,
    bounds: Optional[List[Tuple[float, float]]] = None,
    historical_spend: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Maximize predicted weekly media revenue subject to total budget and channel bounds.

    Uses scipy.optimize.minimize with method='SLSQP'.
    """
    n_ch = len(MEDIA_COLS)
    if total_budget < 0.0:
        raise ValueError(f"total_budget must be >= 0, got {total_budget}.")

    if bounds is None:
        bounds = [(0.0, float(total_budget)) for _ in range(n_ch)]
    if len(bounds) != n_ch:
        raise ValueError(f"Expected {n_ch} channel bounds, got {len(bounds)}.")

    min_sum = sum(b[0] for b in bounds)
    max_sum = sum(b[1] for b in bounds)
    if not (min_sum - 1e-6 <= total_budget <= max_sum + 1e-6):
        raise ValueError(
            f"Infeasible budget {total_budget:.2f}: bounds sum to [{min_sum:.2f}, {max_sum:.2f}]."
        )

    betas = results.model.coef_[:n_ch]
    alphas = np.array([results.media_params[ch].alpha for ch in MEDIA_COLS], dtype=np.float64)
    gammas = np.array([results.media_params[ch].gamma for ch in MEDIA_COLS], dtype=np.float64)

    def predict_media_revenue(spend: np.ndarray) -> float:
        s = np.maximum(np.asarray(spend, dtype=np.float64), 0.0)
        ratio_pow = np.power(s / gammas, alphas)
        sat = ratio_pow / (1.0 + ratio_pow)
        return float(np.dot(betas, sat))

    def neg_revenue(spend: np.ndarray) -> float:
        return -predict_media_revenue(spend)

    # Feasible initial guess
    if historical_spend is not None and np.sum(historical_spend) > 0:
        x0 = np.asarray(historical_spend, dtype=np.float64) * (
            total_budget / float(np.sum(historical_spend))
        )
    else:
        x0 = np.full(n_ch, total_budget / n_ch, dtype=np.float64)
    x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

    res = minimize(
        neg_revenue,
        x0=x0,
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "eq", "fun": lambda s: float(np.sum(s) - total_budget)}],
        options={"ftol": 1e-9, "maxiter": 500},
    )

    opt_spend = np.clip(res.x, [b[0] for b in bounds], [b[1] for b in bounds])
    opt_rev = predict_media_revenue(opt_spend)

    hist_rev = (
        predict_media_revenue(historical_spend)
        if historical_spend is not None
        else None
    )
    lift_abs = (opt_rev - hist_rev) if hist_rev is not None else None
    lift_pct = (
        ((opt_rev - hist_rev) / hist_rev * 100.0)
        if (hist_rev is not None and hist_rev > 0)
        else None
    )

    return {
        "success": bool(res.success),
        "message": str(res.message),
        "channels": MEDIA_COLS,
        "optimal_spend": dict(zip(MEDIA_COLS, opt_spend.tolist())),
        "optimal_revenue": opt_rev,
        "historical_revenue": hist_rev,
        "revenue_lift_abs": lift_abs,
        "revenue_lift_pct": lift_pct,
    }
