"""Clean single-page Marketing Budget Planner dashboard."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import (
    MEDIA_COLS,
    ModelResults,
    load_data,
    tune_mmm_hyperparameters,
)
from src.optimizer import compute_revenue_waterfall, optimize_budget
from src.transforms import hill_saturation

# --- Color Palette (zero harsh red) ---
NAVY = "#0F172A"
WHITE = "#FFFFFF"
CANVAS = "#F8FAFC"
CYAN = "#06B6D4"
CORAL = "#FF7A59"
GRAY = "#94A3B8"
MUTED = "#64748B"
SOFT_BG = "#F1F5F9"
SOFT_CYAN = "rgba(6, 182, 212, 0.12)"
SOFT_CORAL = "rgba(255, 122, 89, 0.14)"

CHANNEL_LABELS: Dict[str, str] = {
    "tv_S": "TV",
    "ooh_S": "Out-of-Home",
    "print_S": "Print",
    "search_S": "Search",
    "facebook_S": "Facebook",
}

CHANNEL_CURVE_COLORS: Dict[str, str] = {
    "tv_S": NAVY,
    "ooh_S": CYAN,
    "print_S": GRAY,
    "search_S": "#0284C7",
    "facebook_S": CORAL,
}


def fmt_dollars(value: float) -> str:
    """Format a dollar amount cleanly without decimals."""
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def fmt_compact(value: float) -> str:
    """Format a dollar figure compactly for chart labels."""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.2f}M"
    if abs_val >= 1_000:
        return f"{sign}${abs_val / 1_000:.1f}K"
    return f"{sign}${abs_val:,.0f}"


def predict_weekly_channel_sales(
    results: ModelResults, channel: str, spend: float
) -> float:
    """Predict weekly sales driven by one channel at a given weekly spend."""
    idx = MEDIA_COLS.index(channel)
    beta = float(results.model.coef_[idx])
    params = results.media_params[channel]
    s = np.array([max(float(spend), 0.0)], dtype=np.float64)
    return float(beta * hill_saturation(s, alpha=params.alpha, gamma=params.gamma)[0])


def predict_weekly_total_sales(results: ModelResults, spends: np.ndarray) -> float:
    """Predict combined weekly sales driven by all five paid channels."""
    return sum(
        predict_weekly_channel_sales(results, ch, float(s))
        for ch, s in zip(MEDIA_COLS, spends)
    )


def growth_status(results: ModelResults, channel: str, spend: float, mean_spend: float) -> str:
    """Return a plain-language growth label at the current spend level."""
    step = max(mean_spend * 0.05, 50.0)
    rev_now = predict_weekly_channel_sales(results, channel, spend)
    rev_next = predict_weekly_channel_sales(results, channel, spend + step)
    rev_at_mean = predict_weekly_channel_sales(results, channel, mean_spend)
    slope_now = (rev_next - rev_now) / step
    avg_return = rev_at_mean / mean_spend if mean_spend > 0 else 0.0
    if slope_now >= avg_return * 1.15:
        return "Still growing fast"
    if slope_now >= avg_return * 0.65:
        return "Room to grow"
    return "Leveling off"


def compute_smart_bounds(
    hist_mean: np.ndarray, total_budget: float
) -> List[Tuple[float, float]]:
    """Build feasible proportional spend bounds for any target total budget."""
    base_total = float(np.sum(hist_mean))
    scale = (total_budget / base_total) if base_total > 0 else 1.0
    return [(0.5 * float(s) * scale, 1.5 * float(s) * scale) for s in hist_mean]


@st.cache_data(show_spinner="Preparing your sales view...")
def load_planner_data():
    """Load weekly sales data and fit the underlying budget planner."""
    df = load_data(REPO_ROOT / "data" / "dt_simulated_weekly.csv")
    results = tune_mmm_hyperparameters(df, train_size=166, n_trials=80, seed=42)
    waterfall = compute_revenue_waterfall(df, results, train_size=166)

    n_weeks = float(len(df))
    spend_totals = df[MEDIA_COLS].sum().to_numpy(dtype=np.float64)
    hist_mean = df[MEDIA_COLS].mean().to_numpy(dtype=np.float64)

    paid_rows = waterfall[waterfall["Category"] == "Paid Media"].copy()
    paid_weekly = {
        row["Component"]: float(row["Revenue"]) / n_weeks
        for _, row in paid_rows.iterrows()
    }
    base_weekly = (
        float(waterfall[waterfall["Category"] != "Paid Media"]["Revenue"].sum())
        / n_weeks
    )
    total_weekly_sales = base_weekly + sum(paid_weekly.values())

    return_per_dollar = {}
    for idx, ch in enumerate(MEDIA_COLS):
        total_ch_rev = float(paid_rows.loc[paid_rows["Component"] == ch, "Revenue"].iloc[0])
        return_per_dollar[ch] = (
            total_ch_rev / float(spend_totals[idx]) if spend_totals[idx] > 0 else 0.0
        )

    return results, hist_mean, base_weekly, paid_weekly, total_weekly_sales, return_per_dollar


def inject_styles() -> None:
    """Apply clean, borderless, lineless styling with zero harsh red tones."""
    st.markdown(
        f"""
<style>
  /* Hide Streamlit chrome, top accent strip, footer, and divider clutter */
  header[data-testid="stHeader"] {{ background: transparent; height: 0; min-height: 0; }}
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{ display: none !important; }}
  hr {{ display: none !important; }}

  /* Soft off-white canvas */
  .stApp, [data-testid="stAppViewContainer"] {{
    background-color: {CANVAS};
    color: {NAVY};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  }}

  .block-container {{
    max-width: 1240px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    padding-left: 2.2rem;
    padding-right: 2.2rem;
  }}

  /* Page Title */
  .page-title {{
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: {NAVY};
    margin: 0 0 1.6rem 0;
    line-height: 1.15;
  }}
  .page-subtitle {{
    font-size: 0.92rem;
    font-weight: 500;
    color: {MUTED};
    margin: 0;
  }}

  /* Hero KPI cards */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.25rem;
    margin-bottom: 2rem;
  }}
  .kpi-card {{
    background: {WHITE};
    border-radius: 20px;
    padding: 1.65rem 1.85rem;
    box-shadow: 0 4px 24px rgba(15, 23, 42, 0.04);
    border: none;
  }}
  .kpi-card.navy {{
    background: {NAVY};
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.14);
  }}
  .kpi-label {{
    font-size: 0.85rem;
    font-weight: 600;
    color: {MUTED};
    margin-bottom: 0.55rem;
    letter-spacing: 0.01em;
  }}
  .kpi-card.navy .kpi-label {{
    color: {CYAN};
  }}
  .kpi-card.coral-accent .kpi-label {{
    color: {MUTED};
  }}
  .kpi-value {{
    font-size: 2.3rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: {NAVY};
    line-height: 1.1;
  }}
  .kpi-card.navy .kpi-value {{
    color: {WHITE};
  }}
  .kpi-card.coral-accent .kpi-value {{
    color: {CORAL};
  }}
  .kpi-pill {{
    display: inline-block;
    margin-top: 0.65rem;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background: {SOFT_CYAN};
    color: #0E7490;
  }}
  .kpi-card.navy .kpi-pill {{
    background: rgba(6, 182, 212, 0.18);
    color: #67E8F9;
  }}
  .kpi-card.coral-accent .kpi-pill {{
    background: {SOFT_CORAL};
    color: {CORAL};
  }}

  /* Borderless white section cards */
  .st-key-left_card,
  .st-key-right_card,
  .st-key-sim_card {{
    background: {WHITE};
    border-radius: 22px;
    padding: 1.65rem 1.8rem 1.4rem 1.8rem;
    box-shadow: 0 4px 24px rgba(15, 23, 42, 0.04);
    border: none !important;
  }}

  .section-title {{
    font-size: 1.15rem;
    font-weight: 700;
    color: {NAVY};
    letter-spacing: -0.015em;
    margin: 0 0 0.25rem 0;
  }}
  .section-kicker {{
    font-size: 0.82rem;
    font-weight: 500;
    color: {MUTED};
    margin: 0 0 0.85rem 0;
  }}

  /* Primary Action Button in Warm Coral */
  div.stButton > button {{
    background-color: {CORAL} !important;
    color: {WHITE} !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    padding: 0.68rem 1.35rem !important;
    width: 100% !important;
    box-shadow: 0 6px 18px rgba(255, 122, 89, 0.28) !important;
    transition: transform 0.12s ease, opacity 0.12s ease !important;
  }}
  div.stButton > button:hover {{
    opacity: 0.92 !important;
    transform: translateY(-1px) !important;
    color: {WHITE} !important;
    border: none !important;
  }}
  div.stButton > button:focus,
  div.stButton > button:active {{
    background-color: {CORAL} !important;
    color: {WHITE} !important;
    border: none !important;
    box-shadow: 0 0 0 3px rgba(255, 122, 89, 0.28) !important;
  }}

  /* Clean borderless Total Budget input */
  div[data-testid="stNumberInput"] label {{
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    color: {MUTED} !important;
  }}
  div[data-testid="stNumberInput"] div[data-baseweb="input"] {{
    background: {SOFT_BG} !important;
    border: none !important;
    border-radius: 12px !important;
    box-shadow: none !important;
  }}
  div[data-testid="stNumberInput"] input {{
    color: {NAVY} !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
  }}
  div[data-testid="stNumberInput"] button {{
    background: transparent !important;
    border: none !important;
    color: {NAVY} !important;
  }}

  /* Style sliders in Electric Cyan (no red!) */
  div[data-testid="stSlider"] {{
    padding-top: 0.25rem;
    padding-bottom: 0.1rem;
  }}
  div[data-testid="stSlider"] div[data-baseweb="slider"] div[role="slider"] {{
    background-color: {CYAN} !important;
    border: 3px solid {WHITE} !important;
    box-shadow: 0 2px 8px rgba(6, 182, 212, 0.45) !important;
    width: 18px !important;
    height: 18px !important;
  }}
  div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child {{
    background-color: {CYAN} !important;
  }}
  div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div {{
    background-color: #E2E8F0 !important;
    height: 6px !important;
    border-radius: 999px !important;
  }}
  div[data-testid="stSlider"] [data-testid="stThumbValue"] {{
    color: {NAVY} !important;
    font-weight: 700 !important;
    font-size: 0.8rem !important;
  }}
  div[data-testid="stSlider"] [data-testid="stTickBarMin"],
  div[data-testid="stSlider"] [data-testid="stTickBarMax"] {{
    color: {GRAY} !important;
    font-size: 0.72rem !important;
  }}

  /* Simulator channel comparison rows */
  .sim-legend {{
    display: flex;
    gap: 1.25rem;
    align-items: center;
    margin: 1rem 0 0.75rem 0;
    font-size: 0.82rem;
    font-weight: 600;
    color: {MUTED};
  }}
  .dot {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 999px;
    margin-right: 0.4rem;
    vertical-align: middle;
  }}
  .ch-name {{
    font-size: 0.96rem;
    font-weight: 700;
    color: {NAVY};
    padding-top: 0.85rem;
  }}
  .compare-wrap {{
    padding-top: 0.4rem;
    padding-bottom: 0.7rem;
  }}
  .bar-row {{
    display: grid;
    grid-template-columns: 1fr 78px;
    gap: 0.6rem;
    align-items: center;
    margin-bottom: 0.35rem;
  }}
  .bar-track {{
    background: {SOFT_BG};
    height: 9px;
    border-radius: 999px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
  }}
  .bar-amt {{
    font-size: 0.82rem;
    font-weight: 700;
    text-align: right;
    white-space: nowrap;
  }}
  .alloc-pill {{
    display: inline-block;
    margin-top: 1.7rem;
    padding: 0.42rem 0.9rem;
    border-radius: 999px;
    font-size: 0.84rem;
    font-weight: 700;
    background: {SOFT_CYAN};
    color: #0E7490;
  }}
  .alloc-pill.off {{
    background: {SOFT_CORAL};
    color: {CORAL};
  }}
  .sim-footer-spacer {{
    height: 0.6rem;
  }}

  /* Make Plotly containers strictly borderless */
  [data-testid="stPlotlyChart"] {{
    border: none !important;
  }}

  @media (max-width: 900px) {{
    .kpi-grid {{
      grid-template-columns: 1fr;
    }}
  }}
</style>
        """,
        unsafe_allow_html=True,
    )


def build_sales_breakdown_chart(
    base_weekly: float,
    paid_weekly: Dict[str, float],
    total_weekly_sales: float,
    return_per_dollar: Dict[str, float],
) -> go.Figure:
    """Horizontal bar chart showing weekly sales from Base Demand and each ad channel."""
    ordered_paid = sorted(MEDIA_COLS, key=lambda ch: paid_weekly[ch])
    paid_labels = [CHANNEL_LABELS[ch] for ch in ordered_paid]
    paid_vals = [paid_weekly[ch] for ch in ordered_paid]
    paid_text = [
        f"  {fmt_compact(paid_weekly[ch])}  ·  ${return_per_dollar[ch]:.2f} back per $1"
        for ch in ordered_paid
    ]
    paid_hover = [
        f"<b>{CHANNEL_LABELS[ch]}</b><br>"
        f"{fmt_dollars(paid_weekly[ch])} sales per week<br>"
        f"{CHANNEL_LABELS[ch]} brings in ~${return_per_dollar[ch]:.2f} for every $1 spent"
        for ch in ordered_paid
    ]

    base_share = (base_weekly / total_weekly_sales * 100.0) if total_weekly_sales > 0 else 0.0
    base_text = f"  {fmt_compact(base_weekly)}  ·  {base_share:.0f}% of sales"
    base_hover = (
        f"<b>Base Demand</b><br>"
        f"{fmt_dollars(base_weekly)} sales per week<br>"
        f"Regular demand without paid ads ({base_share:.0f}% of total)"
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        row_heights=[0.20, 0.80],
        vertical_spacing=0.14,
        shared_xaxes=False,
    )

    # Row 1: Base Demand (Neutral Cool Gray)
    fig.add_trace(
        go.Bar(
            x=[base_weekly],
            y=["Base Demand"],
            orientation="h",
            marker=dict(color=GRAY, line=dict(width=0), cornerradius=8),
            text=[base_text],
            textposition="outside",
            textfont=dict(color=NAVY, size=12, family="sans-serif"),
            hovertext=[base_hover],
            hoverinfo="text",
            cliponaxis=False,
            showlegend=False,
            width=0.58,
        ),
        row=1,
        col=1,
    )

    # Row 2: 5 Paid Channels (Electric Cyan)
    fig.add_trace(
        go.Bar(
            x=paid_vals,
            y=paid_labels,
            orientation="h",
            marker=dict(color=CYAN, line=dict(width=0), cornerradius=8),
            text=paid_text,
            textposition="outside",
            textfont=dict(color=NAVY, size=12, family="sans-serif"),
            hovertext=paid_hover,
            hoverinfo="text",
            cliponaxis=False,
            showlegend=False,
            width=0.58,
        ),
        row=2,
        col=1,
    )

    max_paid = max(paid_vals) if paid_vals else 1.0
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        showticklabels=False,
        range=[0, max(base_weekly * 1.52, 1.0)],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        showticklabels=False,
        range=[0, max_paid * 1.72],
        row=2,
        col=1,
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(color=NAVY, size=13, family="sans-serif"),
        ticks="",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        showline=False,
        tickfont=dict(color=NAVY, size=13, family="sans-serif"),
        ticks="",
        row=2,
        col=1,
    )

    fig.update_layout(
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        height=350,
        margin=dict(l=8, r=18, t=8, b=8),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(color=WHITE, size=13),
        ),
    )
    return fig


def build_room_to_grow_chart(
    results: ModelResults,
    hist_mean: np.ndarray,
    current_spend: Dict[str, float],
) -> go.Figure:
    """Smooth diminishing-returns curves with one live marker dot per channel."""
    fig = go.Figure()
    multipliers = np.linspace(0.0, 3.0, 90)
    x_pct = multipliers * 100.0

    for i, ch in enumerate(MEDIA_COLS):
        label = CHANNEL_LABELS[ch]
        color = CHANNEL_CURVE_COLORS[ch]
        mean_s = float(hist_mean[i])
        spend_grid = multipliers * mean_s
        y_vals = np.array(
            [predict_weekly_channel_sales(results, ch, float(s)) for s in spend_grid],
            dtype=np.float64,
        )
        curve_hover = [
            f"<b>{label}</b><br>"
            f"Spend: {fmt_dollars(float(s))} / wk<br>"
            f"Estimated sales: {fmt_dollars(float(r))}"
            for s, r in zip(spend_grid, y_vals)
        ]

        fig.add_trace(
            go.Scatter(
                x=x_pct,
                y=y_vals,
                mode="lines",
                name=label,
                line=dict(color=color, width=2.8, shape="spline"),
                hovertext=curve_hover,
                hoverinfo="text",
            )
        )

        cur_s = float(current_spend[ch])
        cur_pct = (cur_s / mean_s * 100.0) if mean_s > 0 else 0.0
        cur_pct_clipped = min(cur_pct, 300.0)
        cur_r = predict_weekly_channel_sales(results, ch, cur_s)
        status = growth_status(results, ch, cur_s, mean_s)
        dot_hover = (
            f"<b>{label} (Current)</b><br>"
            f"Spend: {fmt_dollars(cur_s)} / wk<br>"
            f"Estimated sales: {fmt_dollars(cur_r)}<br>"
            f"{status}"
        )

        fig.add_trace(
            go.Scatter(
                x=[cur_pct_clipped],
                y=[cur_r],
                mode="markers",
                name=f"{label} current",
                showlegend=False,
                marker=dict(
                    color=color,
                    size=12,
                    line=dict(color=WHITE, width=2.5),
                ),
                hovertext=[dot_hover],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        height=350,
        margin=dict(l=8, r=14, t=12, b=36),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=12, color=NAVY),
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showline=False,
            tickvals=[0, 100, 200, 300],
            ticktext=["0%", "Typical", "2x", "3x"],
            tickfont=dict(color=MUTED, size=12),
            title=dict(text="Spend vs. Typical Week", font=dict(color=MUTED, size=12)),
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            showline=False,
            tickprefix="$",
            tickformat=".2s",
            tickfont=dict(color=MUTED, size=12),
        ),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(color=WHITE, size=13),
        ),
    )
    return fig


def build_kpi_html(
    current_total_spend: float,
    current_sales_driven: float,
    avg_mult: float,
    extra_display: str,
    extra_pill: str,
) -> str:
    """Return flat (zero-indentation) HTML for the three hero KPI cards."""
    return (
        '<div class="kpi-grid">'
        '<div class="kpi-card navy">'
        '<div class="kpi-label">Total Ad Spend</div>'
        f'<div class="kpi-value">{fmt_dollars(current_total_spend)}</div>'
        '<div class="kpi-pill">per week</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-label">Total Sales Driven</div>'
        f'<div class="kpi-value">{fmt_dollars(current_sales_driven)}</div>'
        f'<div class="kpi-pill">${avg_mult:.2f} back per $1</div>'
        '</div>'
        '<div class="kpi-card coral-accent">'
        '<div class="kpi-label">Extra Sales with Smart Split</div>'
        f'<div class="kpi-value">{extra_display}</div>'
        f'<div class="kpi-pill">{extra_pill}</div>'
        '</div>'
        '</div>'
    )


def build_compare_bars_html(
    cur_val: float, rec_val: float, cur_pct: float, rec_pct: float
) -> str:
    """Return flat (zero-indentation) HTML for Current vs Recommended bars."""
    return (
        '<div class="compare-wrap">'
        '<div class="bar-row">'
        f'<div class="bar-track"><div class="bar-fill" style="width:{cur_pct:.1f}%;background:{CYAN};"></div></div>'
        f'<div class="bar-amt" style="color:{CYAN};">{fmt_dollars(cur_val)}</div>'
        '</div>'
        '<div class="bar-row">'
        f'<div class="bar-track"><div class="bar-fill" style="width:{rec_pct:.1f}%;background:{CORAL};"></div></div>'
        f'<div class="bar-amt" style="color:{CORAL};">{fmt_dollars(rec_val)}</div>'
        '</div>'
        '</div>'
    )


def main() -> None:
    st.set_page_config(
        page_title="Marketing Budget Planner",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_styles()

    (
        results,
        hist_mean,
        base_weekly,
        paid_weekly,
        total_weekly_sales,
        return_per_dollar,
    ) = load_planner_data()

    default_budget = float(round(np.sum(hist_mean), -2))

    # Initialize widget state once with exact sum == default_budget
    if "total_budget" not in st.session_state:
        st.session_state["total_budget"] = default_budget
    if not all(f"sim_spend_{ch}" in st.session_state for ch in MEDIA_COLS):
        init_spends = {ch: float(round(hist_mean[i], -2)) for i, ch in enumerate(MEDIA_COLS)}
        init_diff = default_budget - sum(init_spends.values())
        if abs(init_diff) >= 1.0:
            largest_init = max(init_spends, key=lambda k: init_spends[k])
            init_spends[largest_init] = max(0.0, init_spends[largest_init] + init_diff)
        for ch, val in init_spends.items():
            st.session_state[f"sim_spend_{ch}"] = val

    total_budget = float(st.session_state["total_budget"])
    bounds = compute_smart_bounds(hist_mean, total_budget)
    opt = optimize_budget(
        results,
        total_budget=total_budget,
        bounds=bounds,
        historical_spend=hist_mean,
    )
    recommended: Dict[str, float] = {
        ch: float(round(opt["optimal_spend"][ch], -2)) for ch in MEDIA_COLS
    }
    # Keep recommended sum exactly aligned with rounded total budget
    diff_rec = total_budget - sum(recommended.values())
    if abs(diff_rec) >= 1.0:
        largest_ch = max(recommended, key=lambda k: recommended[k])
        recommended[largest_ch] = max(0.0, recommended[largest_ch] + diff_rec)

    current_spend: Dict[str, float] = {
        ch: float(st.session_state[f"sim_spend_{ch}"]) for ch in MEDIA_COLS
    }
    current_spend_vec = np.array([current_spend[ch] for ch in MEDIA_COLS], dtype=np.float64)
    recommended_vec = np.array([recommended[ch] for ch in MEDIA_COLS], dtype=np.float64)
    current_total_spend = float(np.sum(current_spend_vec))
    current_sales_driven = predict_weekly_total_sales(results, current_spend_vec)
    smart_sales_driven = predict_weekly_total_sales(results, recommended_vec)
    extra_sales = smart_sales_driven - current_sales_driven
    is_smart_active = all(abs(current_spend[ch] - recommended[ch]) < 1.0 for ch in MEDIA_COLS)
    spend_gap = current_total_spend - total_budget

    def apply_smart_split() -> None:
        for ch in MEDIA_COLS:
            st.session_state[f"sim_spend_{ch}"] = float(recommended[ch])

    # --- Header ---
    st.markdown('<div class="page-title">Marketing Budget Planner</div>', unsafe_allow_html=True)

    # --- Block 1: Top Hero Strip (3 Minimal KPI Cards) ---
    avg_mult = (
        current_sales_driven / current_total_spend if current_total_spend > 0 else 0.0
    )
    if is_smart_active:
        extra_display = "$0"
        extra_pill = "Smart Split active"
    elif abs(spend_gap) >= 100:
        extra_display = (
            f"+{fmt_dollars(extra_sales)}" if extra_sales >= 0 else fmt_dollars(extra_sales)
        )
        extra_pill = f"at {fmt_dollars(total_budget)} budget"
    elif extra_sales > 0:
        lift_pct = (
            (extra_sales / current_sales_driven * 100.0) if current_sales_driven > 0 else 0.0
        )
        extra_display = f"+{fmt_dollars(extra_sales)}"
        extra_pill = f"+{lift_pct:.0f}% per week"
    else:
        extra_display = "$0"
        extra_pill = "Best mix for budget"

    st.markdown(
        build_kpi_html(
            current_total_spend,
            current_sales_driven,
            avg_mult,
            extra_display,
            extra_pill,
        ),
        unsafe_allow_html=True,
    )

    # --- Block 2: Visual Insights Row (2 Clean Side-by-Side Charts) ---
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        with st.container(key="left_card"):
            st.markdown(
                '<div class="section-title">Where Your Sales Came From</div>'
                '<div class="section-kicker">Weekly sales &amp; return per $1 spent</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_sales_breakdown_chart(
                    base_weekly, paid_weekly, total_weekly_sales, return_per_dollar
                ),
                width="stretch",
                config={"displayModeBar": False},
            )

    with col_right:
        with st.container(key="right_card"):
            st.markdown(
                '<div class="section-title">Room to Grow</div>'
                '<div class="section-kicker">Dot shows your current spend</div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(
                build_room_to_grow_chart(results, hist_mean, current_spend),
                width="stretch",
                config={"displayModeBar": False},
            )

    st.markdown('<div class="sim-footer-spacer"></div>', unsafe_allow_html=True)

    # --- Block 3: Interactive Budget Simulator ---
    with st.container(key="sim_card"):
        st.markdown('<div class="section-title">Smart Budget Split</div>', unsafe_allow_html=True)

        top_budget_col, top_pill_col, top_btn_col = st.columns([1.4, 1.4, 1.1], gap="medium")
        with top_budget_col:
            st.number_input(
                "Total Budget (per week)",
                min_value=5000.0,
                max_value=float(round(default_budget * 3.0, -2)),
                step=1000.0,
                key="total_budget",
                format="%.0f",
            )
        with top_pill_col:
            if abs(spend_gap) < 100:
                pill_cls = "alloc-pill"
                pill_txt = f"Allocated {fmt_dollars(current_total_spend)}"
            elif spend_gap > 0:
                pill_cls = "alloc-pill off"
                pill_txt = f"{fmt_dollars(spend_gap)} over budget"
            else:
                pill_cls = "alloc-pill off"
                pill_txt = f"{fmt_dollars(-spend_gap)} unallocated"
            st.markdown(f'<div class="{pill_cls}">{pill_txt}</div>', unsafe_allow_html=True)
        with top_btn_col:
            st.markdown('<div style="height:1.55rem;"></div>', unsafe_allow_html=True)
            st.button("Apply Smart Split", on_click=apply_smart_split)

        st.markdown(
            f"""
<div class="sim-legend">
  <span><span class="dot" style="background:{CYAN};"></span>Current Spend</span>
  <span><span class="dot" style="background:{CORAL};"></span>Recommended Spend</span>
</div>
            """,
            unsafe_allow_html=True,
        )

        # Shared bar scale across all 5 channel comparisons
        bar_max = max(
            max(current_spend.values()),
            max(recommended.values()),
            1.0,
        )

        for i, ch in enumerate(MEDIA_COLS):
            label = CHANNEL_LABELS[ch]
            cur_val = current_spend[ch]
            rec_val = recommended[ch]
            slider_max = float(
                max(
                    round(hist_mean[i] * 3.0, -2),
                    round(total_budget * 0.65, -2),
                    round(rec_val * 1.15, -2),
                    round(cur_val, -2),
                    1000.0,
                )
            )
            cur_pct = min(100.0, cur_val / bar_max * 100.0)
            rec_pct = min(100.0, rec_val / bar_max * 100.0)

            c_name, c_slider, c_bars = st.columns([0.9, 2.0, 1.8], gap="medium")
            with c_name:
                st.markdown(f'<div class="ch-name">{label}</div>', unsafe_allow_html=True)
            with c_slider:
                st.slider(
                    label,
                    min_value=0.0,
                    max_value=slider_max,
                    step=100.0,
                    key=f"sim_spend_{ch}",
                    label_visibility="collapsed",
                    format="$%.0f",
                )
            with c_bars:
                st.markdown(
                    build_compare_bars_html(cur_val, rec_val, cur_pct, rec_pct),
                    unsafe_allow_html=True,
                )


if __name__ == "__main__":
    main()
