"""Interactive Streamlit + Plotly dashboard for MMM attribution and budget optimization."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure repo root is on sys.path when launched via `streamlit run app/dashboard.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import (
    MEDIA_COLS,
    fit_ols_baseline,
    load_data,
    tune_mmm_hyperparameters,
)
from src.optimizer import (
    compute_channel_roas_bootstrap,
    compute_response_curves,
    compute_revenue_waterfall,
    optimize_budget,
)

st.set_page_config(
    page_title="MMM & Budget Optimizer",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(show_spinner="Fitting Constrained Ridge MMM & 500-iteration bootstrap...")
def run_mmm_pipeline(n_trials: int = 80, n_boot: int = 500):
    df = load_data(REPO_ROOT / "data" / "dt_simulated_weekly.csv")
    ols_res = fit_ols_baseline(df, train_size=166)
    ridge_res = tune_mmm_hyperparameters(
        df, train_size=166, n_trials=n_trials, seed=42
    )
    waterfall = compute_revenue_waterfall(df, ridge_res, train_size=166)
    roas_df = compute_channel_roas_bootstrap(
        df, ridge_res, n_boot=n_boot, block_size=8, train_size=166, seed=42
    )
    curves = compute_response_curves(df, ridge_res)
    return df, ols_res, ridge_res, waterfall, roas_df, curves


def main() -> None:
    st.title("Marketing Mix Modeling (MMM) & Budget Optimizer")
    st.caption(
        "Meta Robyn `dt_simulated_weekly` (208 weeks) • Geometric Adstock + Hill Saturation • "
        "Non-Negative Constrained Ridge & SLSQP Budget Allocation"
    )

    df, ols_res, ridge_res, waterfall, roas_df, curves = run_mmm_pipeline()

    # --- Top KPIs ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Holdout NRMSE (Ridge)", f"{ridge_res.test_nrmse:.4f}")
    c2.metric("Holdout NRMSE (OLS Baseline)", f"{ols_res['test_nrmse']:.4f}")
    c3.metric("Attribution Realism (DECOMP.RSSD)", f"{ridge_res.decomp_rssd:.4f}")
    c4.metric("Optimal Ridge λ", f"{ridge_res.ridge_lambda:.3f}")

    tab_attr, tab_sat, tab_opt = st.tabs(
        [
            "1. Revenue Waterfall & ROAS",
            "2. Saturation Curves",
            "3. Budget Reallocation Simulator",
        ]
    )

    # --- Tab 1: Revenue Waterfall & ROAS ---
    with tab_attr:
        col_left, col_right = st.columns([1.2, 1.0])

        with col_left:
            st.subheader("Historical Revenue Waterfall Decomposition")
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    x=waterfall["Component"],
                    y=waterfall["Revenue"],
                    text=[f"{s:.1f}%" for s in waterfall["Share (%)"]],
                    textposition="outside",
                    connector={"line": {"color": "rgb(120, 120, 120)"}},
                )
            )
            fig_wf.update_layout(
                yaxis_title="Attributed Revenue",
                xaxis_tickangle=-25,
                height=460,
                margin=dict(t=30, b=80),
            )
            st.plotly_chart(fig_wf, use_container_width=True)

        with col_right:
            st.subheader("Channel ROAS (95% Block-Bootstrap CI)")
            fig_roas = go.Figure()
            fig_roas.add_trace(
                go.Bar(
                    x=roas_df["Channel"],
                    y=roas_df["ROAS"],
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=roas_df["CI_Upper_95"] - roas_df["ROAS"],
                        arrayminus=roas_df["ROAS"] - roas_df["CI_Lower_95"],
                    ),
                    marker_color="#1f77b4",
                )
            )
            fig_roas.update_layout(
                yaxis_title="Return on Ad Spend (ROAS)",
                height=460,
                margin=dict(t=30, b=40),
            )
            st.plotly_chart(fig_roas, use_container_width=True)

        st.dataframe(
            roas_df.style.format(
                {
                    "Total Spend": "{:,.0f}",
                    "Attributed Revenue": "{:,.0f}",
                    "ROAS": "{:.2f}",
                    "CI_Lower_95": "{:.2f}",
                    "CI_Upper_95": "{:.2f}",
                }
            ),
            use_container_width=True,
        )

    # --- Tab 2: Channel Response (Saturation) Curves ---
    with tab_sat:
        st.subheader("Channel Response (Hill Saturation) Curves")
        st.caption(
            "Diamonds mark each channel's historical mean weekly spend to highlight "
            "steep marginal-return regions versus saturated plateaus."
        )
        fig_sat = go.Figure()
        colors = px.colors.qualitative.T10
        for idx, ch in enumerate(MEDIA_COLS):
            c = curves[ch]
            color = colors[idx % len(colors)]
            fig_sat.add_trace(
                go.Scatter(
                    x=c["spend"],
                    y=c["response"],
                    mode="lines",
                    name=ch,
                    line=dict(color=color, width=2.5),
                )
            )
            fig_sat.add_trace(
                go.Scatter(
                    x=[c["mean_spend"]],
                    y=[c["mean_response"]],
                    mode="markers",
                    name=f"{ch} (Mean Spend)",
                    marker=dict(color=color, size=11, symbol="diamond"),
                    showlegend=False,
                )
            )
        fig_sat.update_layout(
            xaxis_title="Weekly Spend",
            yaxis_title="Predicted Weekly Revenue Contribution",
            height=500,
        )
        st.plotly_chart(fig_sat, use_container_width=True)

    # --- Tab 3: Interactive Budget Reallocation Simulator ---
    with tab_opt:
        st.subheader("SLSQP Constrained Budget Allocator")
        hist_mean = df[MEDIA_COLS].mean().to_numpy(dtype=np.float64)
        default_budget = float(np.sum(hist_mean))

        total_budget = st.number_input(
            "Target Weekly Media Budget",
            min_value=1000.0,
            max_value=float(default_budget * 3.0),
            value=round(default_budget, 2),
            step=1000.0,
        )

        st.markdown("**Channel Spend Bounds (Min / Max Weekly Spend)**")
        bounds = []
        bound_cols = st.columns(len(MEDIA_COLS))
        for col_ui, ch, mean_val in zip(bound_cols, MEDIA_COLS, hist_mean):
            with col_ui:
                lo, hi = st.slider(
                    ch,
                    min_value=0.0,
                    max_value=float(max(mean_val * 3.0, total_budget)),
                    value=(round(mean_val * 0.5, 0), round(mean_val * 1.5, 0)),
                    step=500.0,
                )
                bounds.append((float(lo), float(hi)))

        try:
            opt = optimize_budget(
                ridge_res,
                total_budget=total_budget,
                bounds=bounds,
                historical_spend=hist_mean,
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Historical Weekly Media Revenue", f"{opt['historical_revenue']:,.0f}")
            m2.metric("Optimal Weekly Media Revenue", f"{opt['optimal_revenue']:,.0f}")
            m3.metric(
                "Projected Revenue Lift",
                f"{opt['revenue_lift_abs']:+,.0f}",
                delta=f"{opt['revenue_lift_pct']:+.2f}%",
            )

            comp_df = pd.DataFrame(
                {
                    "Channel": MEDIA_COLS,
                    "Current (Mean Weekly)": hist_mean,
                    "Optimal Spend": [opt["optimal_spend"][ch] for ch in MEDIA_COLS],
                }
            )
            comp_melted = comp_df.melt(
                id_vars="Channel", var_name="Allocation", value_name="Weekly Spend"
            )
            fig_comp = px.bar(
                comp_melted,
                x="Channel",
                y="Weekly Spend",
                color="Allocation",
                barmode="group",
                title="Current vs. Optimal Weekly Budget Allocation",
            )
            st.plotly_chart(fig_comp, use_container_width=True)
        except ValueError as exc:
            st.error(str(exc))


if __name__ == "__main__":
    main()
