# Marketing Mix Modeling (MMM) & Budget Optimizer

An end-to-end Marketing Mix Modeling (MMM) and Budget Optimization system built on Meta Robyn's `dt_simulated_weekly` dataset (208 weekly observations spanning 4 years). It pairs geometric adstock carryover and Hill saturation media transformations with non-negative constrained Ridge regression and SLSQP budget optimization.

## Implemented Stages

1. **Data & Diagnostics (`notebooks/01_eda.ipynb`)**: Exploratory data analysis of `data/dt_simulated_weekly.csv`, time-series trends, pairwise spend correlations, funnel-to-spend checks, and VIF multicollinearity diagnostics.
2. **Domain Transforms (`src/transforms.py`)**: Pure NumPy implementations of geometric adstock, Hill saturation, linear trend, and 52-week Fourier seasonality (`tests/test_transforms.py`).
3. **Ridge Modeling & Tuning (`src/model.py`)**: Chronological train/test split (166 train/val weeks, 42 holdout weeks), unregularized OLS baseline, non-negative constrained Ridge regression ($\beta_c \ge 0$), and `TimeSeriesSplit` hyperparameter tuning balancing out-of-sample NRMSE and DECOMP.RSSD (`tests/test_model.py`).
4. **Attribution & Optimizer (`src/optimizer.py`)**: Revenue waterfall decomposition, 500-iteration moving-block bootstrap 95% ROAS confidence intervals, Hill response curves, and `SLSQP` constrained budget allocator (`tests/test_optimizer.py`).
5. **Interactive Dashboard (`app/dashboard.py`, `.streamlit/config.toml`)**: Clean, borderless single-page Streamlit + Plotly **Marketing Budget Planner** built in plain language (Deep Navy, Electric Cyan, Warm Coral, Cool Gray on `#F8FAFC`). Displays three hero KPI cards (**Total Ad Spend**, **Total Sales Driven**, **Extra Sales with Smart Split**), two side-by-side visuals (**Where Your Sales Came From** with return per $1 spent and **Room to Grow** curves with live spend dots), and an interactive **Smart Budget Split** simulator with Current vs. Recommended bars and a one-click **Apply Smart Split** button.

## Repository Structure

```text
Marketing-Mix-Modeling-and-Budget-Optimizer/
├── .streamlit/
│   └── config.toml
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
│   ├── test_transforms.py
│   ├── test_model.py
│   └── test_optimizer.py
├── app/
│   └── dashboard.py
├── AGENTS.md
├── requirements.txt
└── README.md
```

## Setup & Usage

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
python -m streamlit run app/dashboard.py
```
