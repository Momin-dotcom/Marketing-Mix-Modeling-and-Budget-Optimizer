"""Unit tests for pure NumPy media and time-series transformations."""

import numpy as np
import pytest

from src.transforms import (
    fourier_seasonality,
    geometric_adstock,
    hill_saturation,
    linear_trend,
    transform_media,
)


class TestGeometricAdstock:
    def test_zero_decay_is_identity(self):
        x = np.array([10.0, 20.0, 0.0, 5.0])
        np.testing.assert_allclose(geometric_adstock(x, theta=0.0), x)

    def test_impulse_decay(self):
        x = np.array([100.0, 0.0, 0.0, 0.0])
        theta = 0.5
        expected = np.array([100.0, 50.0, 25.0, 12.5])
        np.testing.assert_allclose(geometric_adstock(x, theta=theta), expected)

    def test_invalid_theta_raises(self):
        x = np.array([1.0, 2.0])
        with pytest.raises(ValueError):
            geometric_adstock(x, theta=-0.1)
        with pytest.raises(ValueError):
            geometric_adstock(x, theta=1.0)


class TestHillSaturation:
    def test_bounds_and_half_saturation(self):
        gamma = 50.0
        x = np.array([0.0, gamma, 1e6])
        y = hill_saturation(x, alpha=2.0, gamma=gamma)
        assert y[0] == 0.0
        assert np.isclose(y[1], 0.5)
        assert 0.99 < y[2] < 1.0

    def test_monotonic_increasing(self):
        x = np.linspace(0.0, 500.0, 100)
        y = hill_saturation(x, alpha=1.5, gamma=100.0)
        assert np.all(np.diff(y) >= 0.0)

    def test_invalid_params_raise(self):
        with pytest.raises(ValueError):
            hill_saturation(np.array([1.0]), alpha=0.0, gamma=10.0)
        with pytest.raises(ValueError):
            hill_saturation(np.array([1.0]), alpha=1.0, gamma=-5.0)
        with pytest.raises(ValueError):
            hill_saturation(np.array([-1.0]), alpha=1.0, gamma=10.0)


class TestTransformMedia:
    def test_composition_matches_steps(self):
        x = np.array([0.0, 100.0, 50.0, 0.0])
        expected = hill_saturation(geometric_adstock(x, 0.4), alpha=1.8, gamma=80.0)
        actual = transform_media(x, theta=0.4, alpha=1.8, gamma=80.0)
        np.testing.assert_allclose(actual, expected)


class TestTrendAndSeasonality:
    def test_linear_trend_normalized(self):
        tr = linear_trend(5, normalize=True)
        np.testing.assert_allclose(tr, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_fourier_seasonality_periodicity(self):
        t = np.arange(104, dtype=np.float64)
        feats = fourier_seasonality(t, period=52.0, order=2)
        assert feats.shape == (104, 4)
        np.testing.assert_allclose(feats[:52], feats[52:], atol=1e-12)
