"""OLS baseline, non-negative constrained Ridge regression, and TimeSeriesSplit tuning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from src.transforms import (
    fourier_seasonality,
    geometric_adstock,
    hill_saturation,
    linear_trend,
)

MEDIA_COLS: List[str] = ["tv_S", "ooh_S", "print_S", "search_S", "facebook_S"]
CONTROL_COLS: List[str] = ["competitor_sales_B", "newsletter"]
EVENT_COL: str = "events"
TARGET_COL: str = "revenue"


@dataclass
class ChannelParams:
    """Adstock and Hill saturation hyperparameters for a single media channel."""

    theta: float
    alpha: float
    gamma: float


@dataclass
class ModelResults:
    """Container for fitted ConstrainedRidgeMMM results and evaluation metrics."""

    model: "ConstrainedRidgeMMM"
    media_params: Dict[str, ChannelParams]
    ridge_lambda: float
    feature_names: List[str]
    train_nrmse: float
    test_nrmse: float
    decomp_rssd: float
    cv_nrmse: float


def load_data(path: str | Path = "data/dt_simulated_weekly.csv") -> pd.DataFrame:
    """Load dt_simulated_weekly.csv sorted chronologically by DATE."""
    df = pd.read_csv(path)
    df["DATE"] = pd.to_datetime(df["DATE"])
    return df.sort_values("DATE").reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame, train_size: int = 166
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-series data chronologically without shuffling."""
    if not (1 <= train_size < len(df)):
        raise ValueError(f"train_size must be in [1, {len(df) - 1}], got {train_size}.")
    return df.iloc[:train_size].copy(), df.iloc[train_size:].copy()


def compute_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Root Mean Squared Error scaled by target range."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    denom = float(np.max(y_t) - np.min(y_t))
    return rmse / denom if denom > 0 else rmse


def compute_decomp_rssd(
    spend_totals: np.ndarray, contrib_totals: np.ndarray
) -> float:
    """Root Sum of Squared Differences between spend share and contribution share."""
    spend = np.asarray(spend_totals, dtype=np.float64)
    contrib = np.asarray(contrib_totals, dtype=np.float64)
    spend_sum = float(np.sum(spend))
    contrib_sum = float(np.sum(contrib))
    if spend_sum <= 0 or contrib_sum <= 0:
        return 1.0
    spend_share = spend / spend_sum
    contrib_share = contrib / contrib_sum
    return float(np.sqrt(np.sum((contrib_share - spend_share) ** 2)))


def build_feature_matrix(
    df: pd.DataFrame,
    media_params: Optional[Dict[str, ChannelParams]] = None,
    fourier_order: int = 2,
    train_size: Optional[int] = None,
) -> Tuple[np.ndarray, List[str], Dict[str, Tuple[float, float]]]:
    """Construct the full chronological design matrix.

    Causal media transforms (adstock + Hill) are computed along the chronological
    sequence. Continuous controls are standardized using only the training slice
    ``[:train_size]`` to prevent data leakage.
    """
    n = len(df)
    fit_end = train_size if train_size is not None else n
    t_idx = np.arange(n, dtype=np.float64)

    cols: List[np.ndarray] = []
    names: List[str] = []

    # 1. Paid media features (raw if media_params is None, else adstock + Hill)
    for ch in MEDIA_COLS:
        raw = df[ch].to_numpy(dtype=np.float64)
        if media_params is None:
            cols.append(raw)
        else:
            p = media_params[ch]
            adstocked = geometric_adstock(raw, theta=p.theta)
            saturated = hill_saturation(adstocked, alpha=p.alpha, gamma=p.gamma)
            cols.append(saturated)
        names.append(ch)

    # 2. Linear trend & 52-week Fourier seasonality
    cols.append(linear_trend(n, normalize=True))
    names.append("trend")

    fourier = fourier_seasonality(t_idx, period=52.0, order=fourier_order)
    for k in range(1, fourier_order + 1):
        cols.append(fourier[:, 2 * (k - 1)])
        names.append(f"sin_{k}")
        cols.append(fourier[:, 2 * (k - 1) + 1])
        names.append(f"cos_{k}")

    # 3. Continuous external controls (standardized on training slice)
    scaler_stats: Dict[str, Tuple[float, float]] = {}
    for col in CONTROL_COLS:
        vals = df[col].to_numpy(dtype=np.float64)
        mean = float(np.mean(vals[:fit_end]))
        std = float(np.std(vals[:fit_end]))
        std = std if std > 1e-12 else 1.0
        scaler_stats[col] = (mean, std)
        cols.append((vals - mean) / std)
        names.append(col)

    # 4. Promotional events indicator (non-'na' categories)
    if EVENT_COL in df.columns:
        events_series = df[EVENT_COL].fillna("na").astype(str)
        categories = sorted(c for c in events_series.unique() if c.lower() != "na")
        for cat in categories:
            cols.append((events_series == cat).to_numpy(dtype=np.float64))
            names.append(f"event_{cat}")

    X = np.column_stack(cols)
    return X, names, scaler_stats


class ConstrainedRidgeMMM:
    """Ridge regression with non-negativity constraints on paid media coefficients."""

    def __init__(self, ridge_lambda: float = 1.0, n_nonneg: int = 5) -> None:
        if ridge_lambda < 0.0:
            raise ValueError(f"ridge_lambda must be >= 0, got {ridge_lambda}.")
        self.ridge_lambda = float(ridge_lambda)
        self.n_nonneg = int(n_nonneg)
        self.intercept_: float = 0.0
        self.coef_: np.ndarray = np.array([], dtype=np.float64)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConstrainedRidgeMMM":
        """Fit constrained Ridge via augmented bounded linear least squares."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        _, n_features = X_arr.shape

        # Center X and y so the intercept is unpenalized
        x_mean = np.mean(X_arr, axis=0)
        y_mean = float(np.mean(y_arr))
        X_c = X_arr - x_mean
        y_c = y_arr - y_mean

        if self.ridge_lambda > 0.0:
            reg = np.sqrt(self.ridge_lambda) * np.eye(n_features, dtype=np.float64)
            A = np.vstack([X_c, reg])
            b = np.concatenate([y_c, np.zeros(n_features, dtype=np.float64)])
        else:
            A = X_c
            b = y_c

        lb = np.full(n_features, -np.inf, dtype=np.float64)
        lb[: self.n_nonneg] = 0.0
        ub = np.full(n_features, np.inf, dtype=np.float64)

        res = lsq_linear(A, b, bounds=(lb, ub), method="trf")
        self.coef_ = res.x
        self.intercept_ = float(y_mean - np.dot(x_mean, self.coef_))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target revenue for design matrix X."""
        return self.intercept_ + np.asarray(X, dtype=np.float64) @ self.coef_


def fit_ols_baseline(
    df: pd.DataFrame, train_size: int = 166, fourier_order: int = 2
) -> Dict[str, object]:
    """Fit unregularized OLS on raw spend + controls as a failing baseline."""
    X, names, _ = build_feature_matrix(
        df, media_params=None, fourier_order=fourier_order, train_size=train_size
    )
    y = df[TARGET_COL].to_numpy(dtype=np.float64)

    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    ols = LinearRegression()
    ols.fit(X_train, y_train)

    y_train_pred = ols.predict(X_train)
    y_test_pred = ols.predict(X_test)
    media_coefs = {ch: float(ols.coef_[i]) for i, ch in enumerate(MEDIA_COLS)}

    return {
        "model": ols,
        "feature_names": names,
        "media_coefs": media_coefs,
        "train_nrmse": compute_nrmse(y_train, y_train_pred),
        "test_nrmse": compute_nrmse(y_test, y_test_pred),
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
    }


def tune_mmm_hyperparameters(
    df: pd.DataFrame,
    train_size: int = 166,
    n_trials: int = 80,
    n_splits: int = 4,
    fourier_order: int = 2,
    rssd_weight: float = 0.4,
    seed: int = 42,
) -> ModelResults:
    """Tune (theta_c, alpha_c, gamma_c, lambda) via TimeSeriesSplit CV.

    Balances out-of-sample NRMSE and attribution realism (DECOMP.RSSD).
    """
    rng = np.random.default_rng(seed)
    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    y_train, y_test = y[:train_size], y[train_size:]
    spend_totals_train = df.iloc[:train_size][MEDIA_COLS].sum().to_numpy(dtype=np.float64)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    best_score = np.inf
    best_params: Optional[Dict[str, ChannelParams]] = None
    best_lambda = 1.0
    best_cv_nrmse = np.inf

    for _ in range(n_trials):
        candidate_params: Dict[str, ChannelParams] = {}
        for ch in MEDIA_COLS:
            theta = float(rng.uniform(0.05, 0.75))
            alpha = float(rng.uniform(0.5, 3.0))
            adstocked_train = geometric_adstock(
                df.iloc[:train_size][ch].to_numpy(dtype=np.float64), theta=theta
            )
            max_ad = float(np.max(adstocked_train))
            gamma = float(rng.uniform(0.3, 1.0) * max(max_ad, 1.0))
            candidate_params[ch] = ChannelParams(theta=theta, alpha=alpha, gamma=gamma)

        ridge_lambda = float(10.0 ** rng.uniform(-2.0, 1.5))

        X_full, _, _ = build_feature_matrix(
            df,
            media_params=candidate_params,
            fourier_order=fourier_order,
            train_size=train_size,
        )
        X_train = X_full[:train_size]

        fold_nrmses = []
        for tr_idx, val_idx in tscv.split(X_train):
            m = ConstrainedRidgeMMM(ridge_lambda=ridge_lambda, n_nonneg=len(MEDIA_COLS))
            m.fit(X_train[tr_idx], y_train[tr_idx])
            val_pred = m.predict(X_train[val_idx])
            fold_nrmses.append(compute_nrmse(y_train[val_idx], val_pred))

        cv_nrmse = float(np.mean(fold_nrmses))

        # Fit on full training slice to compute DECOMP.RSSD
        m_full = ConstrainedRidgeMMM(ridge_lambda=ridge_lambda, n_nonneg=len(MEDIA_COLS))
        m_full.fit(X_train, y_train)
        media_contribs = np.sum(
            X_train[:, : len(MEDIA_COLS)] * m_full.coef_[: len(MEDIA_COLS)], axis=0
        )
        rssd = compute_decomp_rssd(spend_totals_train, media_contribs)

        score = cv_nrmse + rssd_weight * rssd
        if score < best_score:
            best_score = score
            best_params = candidate_params
            best_lambda = ridge_lambda
            best_cv_nrmse = cv_nrmse

    assert best_params is not None
    X_full, feature_names, _ = build_feature_matrix(
        df,
        media_params=best_params,
        fourier_order=fourier_order,
        train_size=train_size,
    )
    X_train, X_test = X_full[:train_size], X_full[train_size:]

    final_model = ConstrainedRidgeMMM(ridge_lambda=best_lambda, n_nonneg=len(MEDIA_COLS))
    final_model.fit(X_train, y_train)

    train_pred = final_model.predict(X_train)
    test_pred = final_model.predict(X_test)
    media_contribs = np.sum(
        X_train[:, : len(MEDIA_COLS)] * final_model.coef_[: len(MEDIA_COLS)], axis=0
    )

    return ModelResults(
        model=final_model,
        media_params=best_params,
        ridge_lambda=best_lambda,
        feature_names=feature_names,
        train_nrmse=compute_nrmse(y_train, train_pred),
        test_nrmse=compute_nrmse(y_test, test_pred),
        decomp_rssd=compute_decomp_rssd(spend_totals_train, media_contribs),
        cv_nrmse=best_cv_nrmse,
    )
