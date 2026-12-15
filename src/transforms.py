"""Pure NumPy media and time-series transformations for Marketing Mix Modeling."""

from __future__ import annotations

import numpy as np


def geometric_adstock(x: np.ndarray, theta: float) -> np.ndarray:
    """Apply geometric adstock carryover transformation to a 1D spend series.

    Formula:
        x_adstock[t] = x[t] + theta * x_adstock[t - 1]

    Args:
        x: 1D array of non-negative weekly media spend.
        theta: Decay rate in [0, 1). Higher values produce longer carryover.

    Returns:
        1D float64 array of adstocked spend with the same length as ``x``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("Input `x` must be a 1D array.")
    if not (0.0 <= theta < 1.0):
        raise ValueError(f"Decay rate `theta` must be in [0, 1), got {theta}.")

    out = np.empty_like(arr, dtype=np.float64)
    if arr.size == 0:
        return out

    out[0] = arr[0]
    for t in range(1, arr.size):
        out[t] = arr[t] + theta * out[t - 1]
    return out


def hill_saturation(x: np.ndarray, alpha: float, gamma: float) -> np.ndarray:
    """Apply Hill saturation transformation to capture diminishing returns.

    Formula:
        Hill(x) = x^alpha / (x^alpha + gamma^alpha)

    Args:
        x: Array of non-negative (adstocked) spend values.
        alpha: Shape parameter (> 0). Controls steepness of the S-curve.
        gamma: Half-saturation point (> 0). Spend level where Hill(x) == 0.5.

    Returns:
        Float64 array with values bounded in [0, 1).
    """
    arr = np.asarray(x, dtype=np.float64)
    if np.any(arr < 0):
        raise ValueError("Input `x` must be non-negative.")
    if alpha <= 0.0:
        raise ValueError(f"Shape parameter `alpha` must be > 0, got {alpha}.")
    if gamma <= 0.0:
        raise ValueError(f"Half-saturation `gamma` must be > 0, got {gamma}.")

    # Normalize by gamma for numerical stability across large spend scales.
    ratio = arr / gamma
    ratio_pow = np.power(ratio, alpha)
    return ratio_pow / (1.0 + ratio_pow)


def transform_media(
    x: np.ndarray, theta: float, alpha: float, gamma: float
) -> np.ndarray:
    """Apply geometric adstock followed by Hill saturation to a spend series."""
    adstocked = geometric_adstock(x, theta=theta)
    return hill_saturation(adstocked, alpha=alpha, gamma=gamma)


def linear_trend(n: int, normalize: bool = True) -> np.ndarray:
    """Generate a deterministic linear time index of length ``n``.

    Args:
        n: Number of time periods (must be >= 0).
        normalize: If True, scales the trend to [0, 1] (or [0] when n <= 1).

    Returns:
        1D float64 array of length ``n``.
    """
    if n < 0:
        raise ValueError(f"Length `n` must be >= 0, got {n}.")
    if n == 0:
        return np.array([], dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)
    if normalize and n > 1:
        return idx / float(n - 1)
    return idx


def fourier_seasonality(
    t: np.ndarray, period: float = 52.0, order: int = 2
) -> np.ndarray:
    """Build sine/cosine Fourier terms for annual seasonality.

    Args:
        t: 1D array of time indices (e.g., 0, 1, ..., T-1).
        period: Seasonal cycle length (default 52.0 weeks).
        order: Number of harmonic pairs (returns ``2 * order`` columns).

    Returns:
        2D float64 array of shape ``(len(t), 2 * order)`` with alternating
        ``[sin_1, cos_1, sin_2, cos_2, ...]`` columns.
    """
    time_idx = np.asarray(t, dtype=np.float64)
    if time_idx.ndim != 1:
        raise ValueError("Time index `t` must be a 1D array.")
    if period <= 0.0:
        raise ValueError(f"Period must be > 0, got {period}.")
    if order < 1:
        raise ValueError(f"Order must be >= 1, got {order}.")

    cols = []
    for k in range(1, order + 1):
        angle = 2.0 * np.pi * k * time_idx / period
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.column_stack(cols)
