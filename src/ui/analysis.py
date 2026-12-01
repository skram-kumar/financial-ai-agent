"""'Portfolio Analysis' card: stat cards, risk level, and the four tabs."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.ui import charts, components as ui


def signature(user: dict) -> str:
    """Fingerprint of the inputs, to tell when an analysis is out of date."""
    return json.dumps(
        [user["positions"], user["risk_profile"], user["preferences"]], sort_keys=True, default=str
    )


def stat_cards(response: dict) -> str:
    perf = response.get("performance", {})
    bench = response.get("benchmark_comparison", {})
    total_return = perf.get("total_return_pct")
    alpha = bench.get("alpha_pct")
    bench_name = bench.get("benchmark", "S&P 500")

    if alpha is None:
        vs = ui.stat_card(f"vs {bench_name}", "n/a", "g-pink",
                          tip=f"Live {bench_name} data is unavailable right now, so we can't compare.")
    else:
        vs = ui.stat_card(
            f"vs {bench_name}", ui.points(alpha), "g-pink",
            delta=f"{ui.arrow(alpha)} {'Ahead of' if alpha >= 0 else 'Behind'} the market",
            delta_class=ui.direction_class(alpha),
            tip=f"Your return minus the {bench_name}'s return over the same period.",
        )
    return ui.stat_row([
        ui.stat_card("Total value", ui.money(perf.get("total_value", 0)), "g-cyan",
                     delta=f"Invested {ui.money(perf.get('total_cost', 0))}" if perf.get("total_cost") else None),
        ui.stat_card("Total return", ui.pct(total_return), "g-indigo",
                     delta=(f"{ui.pct(perf.get('annualized_return_pct'))} per year"
                            if perf.get("annualized_return_pct") is not None and perf.get("total_cost") else None)),
        vs,
    ])


def _overview(response: dict) -> None:
    narrative = response.get("narrative")
    if narrative:
        st.markdown(ui.md_safe(narrative))
    elif response.get("observations"):
        st.markdown(ui.md_safe(response["observations"][0]["text"]))

    perf = response.get("performance", {})
    bench = response.get("benchmark_comparison", {})
    conc = response.get("concentration_risk", {})
    rows = [
        ("Money invested", ui.money(perf.get("total_cost"))),
        ("Value today", ui.money(perf.get("total_value"))),
        ("Total return", ui.pct(perf.get("total_return_pct"))),
        ("Average return per year", ui.pct(perf.get("annualized_return_pct"))),
        (f"{bench.get('benchmark', 'Market')} return, same period",
         ui.pct(bench.get("benchmark_return_pct")) if bench.get("benchmark_return_pct") is not None else "n/a"),
    ]
    if conc.get("largest_holding"):
        rows.append(("Largest holding", f"{conc['largest_holding']} ({conc.get('top_position_pct', 0):.0f}%)"))
    ui.render(ui.summary_table(rows))


def _allocation(positions: list[dict]) -> None:
    if not positions:
        ui.render(ui.empty_state("🥧", "No holdings yet", "Add a stock to see how your money is split."))
        return
    st.plotly_chart(charts.allocation_donut(positions), width="stretch", config=charts.CONFIG)


def _holdings(positions: list[dict]) -> None:
    if not positions:
        ui.render(ui.empty_state("📋", "No holdings yet", "Your holdings will show up here."))
        return
    df = pd.DataFrame([{
        "Ticker": p["ticker"],
        "Shares": p["quantity"],
        "Avg buy price": p["avg_cost"],
        "Current price": p["current_price"],
        "Value": p["current_value"],
        "Gain / loss": p["gain_loss_pct"],
    } for p in positions]).sort_values("Value", ascending=False)

    def colour(v):
        return f"color: {'#16A34A' if v >= 0 else '#DC2626'}; font-weight: 700"

    styled = (
        df.style
        .map(colour, subset=["Gain / loss"])
        .format({"Shares": "{:,.4g}", "Avg buy price": "${:,.2f}", "Current price": "${:,.2f}",
                 "Value": "${:,.0f}", "Gain / loss": "{:+.1f}%"})
    )
    st.dataframe(styled, hide_index=True, width="stretch")


def _insights(response: dict) -> None:
    observations = response.get("observations", [])
    if not observations:
        ui.render(ui.empty_state("✨", "Nothing to flag", "No particular concerns stood out."))
        return
    ui.render("".join(ui.insight(o.get("text", ""), o.get("severity", "info")) for o in observations))


def render(analysis: dict | None, current_signature: str) -> None:
    ui.render(ui.card_title("Portfolio Analysis",
                            "A plain-English health check of your investments."))
    if not analysis:
        ui.render(ui.empty_state("📊", "Ready when you are",
                                 "Click “Analyze my portfolio” or ask the advisor how your portfolio is doing."))
        return

    response = analysis["response"]
    if analysis.get("signature") != current_signature:
        ui.render(ui.banner("You've changed your portfolio since this analysis. "
                            "Click “Analyze my portfolio” to refresh it.", kind="blue", icon="🔄"))
    for warning in response.get("data_warnings", []):
        ui.render(ui.banner(warning))

    ui.render(stat_cards(response))
    conc = response.get("concentration_risk", {})
    has_positions = bool(response.get("positions"))
    ui.render(ui.risk_badge(conc.get("flag") if has_positions else None, ui.risk_sentence(conc)))

    positions = response.get("positions", [])
    t1, t2, t3, t4 = st.tabs(["Overview", "Allocation", "Holdings", "Insights"])
    with t1:
        _overview(response)
    with t2:
        _allocation(positions)
    with t3:
        _holdings(positions)
    with t4:
        _insights(response)
    ui.render(ui.disclaimer(response.get("disclaimer", "")))
