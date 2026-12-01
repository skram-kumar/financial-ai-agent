"""Plotly charts for the UI (no build step needed, works on Streamlit Cloud)."""

from __future__ import annotations

import plotly.graph_objects as go

PALETTE = ["#6E8EF5", "#7B5CD6", "#22D3EE", "#EC4899", "#FF7F6B", "#A855F7", "#3B82F6", "#F59E0B", "#10B981"]
_FONT = dict(family="Inter, system-ui, sans-serif", color="#1E2235")
_CONFIG = {"displayModeBar": False, "responsive": True}

PERIODS_PER_YEAR = {"daily": 365, "weekly": 52, "monthly": 12, "yearly": 1}


def allocation_donut(positions: list[dict]) -> go.Figure:
    labels = [p["ticker"] for p in positions]
    values = [p["current_value"] for p in positions]
    total = sum(values) or 1
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=0.62, sort=True,
        marker=dict(colors=PALETTE[: len(labels)] or PALETTE, line=dict(color="#FFFFFF", width=3)),
        textinfo="percent", textfont=dict(size=13, color="#FFFFFF"),
        hovertemplate="<b>%{label}</b><br>$%{value:,.0f}<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(
        height=320, margin=dict(t=10, b=10, l=10, r=10), font=_FONT,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="v", yanchor="middle", y=0.5, x=1.02),
        annotations=[dict(text=f"<b>${total:,.0f}</b><br><span style='font-size:11px;color:#6B7280'>total</span>",
                          x=0.5, y=0.5, showarrow=False, font=dict(size=18, family=_FONT["family"]))],
    )
    return fig


def growth_series(calc: dict) -> tuple[list[int], list[float], list[float]] | None:
    """Year-by-year balance and money put in, using the calculator agent's own formulas."""
    inputs = calc.get("inputs", {})
    kind = calc.get("calculation")
    years = int(inputs.get("period_years") or 0)
    rate = (inputs.get("annual_rate_pct") or 0) / 100
    if years <= 0 or years > 100:
        return None
    xs = list(range(0, years + 1))
    if kind == "dca_future_value":
        amount = inputs.get("contribution") or 0
        n = PERIODS_PER_YEAR.get(inputs.get("frequency"), 12)
        r = rate / n
        balance = [amount * y * n if r == 0 else amount * ((1 + r) ** (y * n) - 1) / r for y in xs]
        put_in = [amount * y * n for y in xs]
        return xs, balance, put_in
    if kind == "lump_sum_future_value":
        principal = inputs.get("principal") or 0
        return xs, [principal * (1 + rate) ** y for y in xs], [principal for _ in xs]
    return None


def growth_chart(xs: list[int], balance: list[float], put_in: list[float]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=put_in, name="Money you put in", mode="lines",
        line=dict(color="#C4B5FD", width=2, dash="dot"),
        hovertemplate="Year %{x}: $%{y:,.0f}<extra>Put in</extra>",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=balance, name="Total value", mode="lines", fill="tozeroy",
        line=dict(color="#7B5CD6", width=3), fillcolor="rgba(123,92,214,0.15)",
        hovertemplate="Year %{x}: $%{y:,.0f}<extra>Total</extra>",
    ))
    fig.update_layout(
        height=220, margin=dict(t=10, b=30, l=10, r=10), font=_FONT,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.25, x=0), hovermode="x unified",
        xaxis=dict(title=None, showgrid=False, ticksuffix="y"),
        yaxis=dict(title=None, gridcolor="#EEEAF8", tickprefix="$", tickformat="~s"),
    )
    return fig


CONFIG = _CONFIG
