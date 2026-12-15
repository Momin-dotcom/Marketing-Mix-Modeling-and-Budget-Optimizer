# AGENTS.md

Guidelines for AI agents working in the **Marketing Mix Modeling (MMM) & Budget Optimizer** repository.

## Project Overview
This repository implements an end-to-end Marketing Mix Modeling and Budget Optimization system using Meta Robyn's `dt_simulated_weekly` dataset (208 weekly observations). It pairs geometric adstock and Hill saturation media transformations with non-negative constrained Ridge regression and SLSQP budget optimization.

## Repository Structure
- `data/dt_simulated_weekly.csv` — 208 weekly observations (4 years) from `facebookexperimental/Robyn`.
- `notebooks/01_eda.ipynb` — Exploratory data analysis, time-series plots, correlation matrix, and VIF multicollinearity diagnostics.
- `src/transforms.py` — Pure NumPy implementations of geometric adstock, Hill saturation, linear trend, and 52-week Fourier seasonality.
- `src/model.py` — Chronological train/test split, OLS baseline, non-negative constrained Ridge regression, and `TimeSeriesSplit` hyperparameter tuning.
- `src/optimizer.py` — Revenue waterfall decomposition, 500-iteration block-bootstrap ROAS confidence intervals, and SLSQP constrained budget allocator.
- `tests/` — Unit tests (`pytest`) verifying transform math, bounds, and optimizer invariants.
- `app/dashboard.py` — Interactive Streamlit + Plotly dashboard for attribution, saturation curves, and live budget reallocation.

## Engineering Conventions
1. **Time-Series Integrity**: Never randomly shuffle `dt_simulated_weekly` data. Always use chronological splits (~166 train/validation weeks, ~42 holdout weeks) and `TimeSeriesSplit` for cross-validation.
2. **Non-Negativity Constraints**: Paid media channel coefficients ($\beta_c$) must be constrained to $\beta_c \ge 0$ in the Ridge model.
3. **Pure NumPy Transforms**: Keep `src/transforms.py` free of heavy framework dependencies—use pure NumPy with clear type hints and concise docstrings.
4. **Reproducibility**: Set explicit random seeds for block-bootstrap resampling and any stochastic search/tuning routines.
5. **Code Quality**: Keep functions small and single-purpose, avoid duplicating logic, and preserve existing comments/docstrings unrelated to your changes.
6. **Documentation**: Always update `README.md` as you work on the project to keep scope, structure, and usage instructions accurate.

## Commands & Verification
- **Run unit tests**:
  ```bash
  pytest tests/
  ```
- **Launch interactive dashboard**:
  ```bash
  streamlit run app/dashboard.py
  ```
