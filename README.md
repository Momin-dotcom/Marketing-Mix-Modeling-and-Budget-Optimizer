# Marketing Mix Modeling (MMM) & Budget Optimizer

An end-to-end Marketing Mix Modeling (MMM) and Budget Optimization system built on Meta Robyn's `dt_simulated_weekly` dataset (208 weekly observations spanning 4 years). It pairs geometric adstock carryover and Hill saturation media transformations with non-negative constrained Ridge regression and SLSQP budget optimization.

## Current Scope

1. **Data & Diagnostics (`notebooks/01_eda.ipynb`)**: Exploratory data analysis of `dt_simulated_weekly.csv`, time-series trends, pairwise spend correlations, and VIF multicollinearity diagnostics.
2. **Domain Transforms (`src/transforms.py`)**: Pure NumPy implementations of geometric adstock, Hill saturation, linear trend, and 52-week Fourier seasonality.
3. **Ridge Modeling & Tuning (`src/model.py`)**: Chronological train/test split (~166 train/val weeks, ~42 holdout weeks), unregularized OLS baseline, non-negative constrained Ridge regression ($\beta_c \ge 0$), and `TimeSeriesSplit` hyperparameter tuning optimizing NRMSE and DECOMP.RSSD.
4. **Attribution & Optimizer (`src/optimizer.py`)**: Revenue waterfall decomposition, 500-iteration block-bootstrap 95% ROAS confidence intervals, and `SLSQP` constrained budget allocator.
5. **Interactive Dashboard (`app/dashboard.py`)**: Streamlit + Plotly web interface for revenue waterfall, saturation curves, ROAS uncertainty, and live budget reallocation.

## Repository Structure

```text
Marketing-Mix-Modeling-and-Budget-Optimizer/
├── data/
│   └── dt_simulated_weekly.csv
├── notebooks/
│   └── 01_eda.ipynb
├── src/
│   ├── __init__.py
│   ├── transforms.py
│   ├── model.py
│   └── optimizer.py
├── tests/
│   └── test_transforms.py
├── app/
│   └── dashboard.py
├── AGENTS.md
├── requirements.txt
└── README.md
```

## Setup & Usage

```bash
pip install -r requirements.txt
pytest tests/
streamlit run app/dashboard.py
```
