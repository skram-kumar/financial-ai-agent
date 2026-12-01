"""
'AI Portfolio Advisor' chat card: quick questions, message history, the
pipeline run with live status, and a card renderer for every kind of answer.

Backend modules are called through their module objects (safety.check,
classifier.classify, ...) so tests can stub them.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import dotenv
import streamlit as st

from src import classifier, llm, router, safety
from src.agents import portfolio_health
from src.ui import analysis as analysis_ui
from src.ui import charts, components as ui

logger = logging.getLogger(__name__)

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
TYPEWRITER_DELAY_S = 0.015

QUICK_QUESTIONS = [
    ("How is my portfolio doing?", "How is my portfolio doing?"),
    ("What's Apple's P/E ratio?", "What's Apple's P/E ratio?"),
    ("$500 a month for 10 years at 8%?",
     "If I invest $500 a month for 10 years at 8%, what will I have?"),
    ("Is my portfolio too risky?", "Is my portfolio too risky?"),
]

AGENT_NAMES = {
    "portfolio_health": "Portfolio Health specialist",
    "market_research": "Market Research specialist",
    "financial_calculator": "Financial Calculator",
    "investment_strategy": "Investment Strategy specialist",
    "financial_planning": "Financial Planning specialist",
    "risk_assessment": "Risk specialist",
    "product_recommendation": "Product Recommendation specialist",
    "predictive_analysis": "Forecasting specialist",
    "customer_support": "Customer Support",
    "general_query": "General assistant",
}

COMING_SOON = {
    "investment_strategy": "Buy, sell and rebalancing ideas tailored to your goals.",
    "financial_planning": "Step-by-step plans for retirement, a house, education or financial independence.",
    "risk_assessment": "Deeper risk measures like volatility, worst-case drops and stress tests.",
    "product_recommendation": "Fund and ETF suggestions that match your risk profile.",
    "predictive_analysis": "Scenario-based outlooks for stocks and markets.",
    "customer_support": "Help with your account, logins and bank connections.",
}

WELCOME = ("Hi 👋 I'm your AI portfolio advisor. Ask me how your portfolio is doing, about any stock, "
           "or to run an investment calculation. Try one of the quick questions above.")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_turn(query: str, user: dict, prior_turns: list[str]) -> dict:
    """Run one chat turn. Returns an `output` dict that render_output() understands."""
    # 1. Length cap BEFORE the safety check (no status, nothing else runs).
    if safety.is_query_too_long(query):
        return {"kind": "too_long", "message": safety.QUERY_TOO_LONG_MESSAGE}

    dotenv.load_dotenv(ENV_PATH, override=True)  # pick up key changes without a restart
    llm.reset_usage()

    with st.status("Checking safety…", expanded=False) as status:
        try:
            verdict = safety.check(query)
            if verdict.blocked:
                status.update(label="Safety check complete", state="complete")
                return {"kind": "blocked", "category": verdict.category, "message": verdict.message}

            status.update(label="Understanding your question…")
            result = classifier.classify(query=query, prior_turns=prior_turns)

            status.update(label="Getting your answer…")
            response = router.route(result=result, user=user)

            portfolio = None
            if result.agent == "risk_assessment" and user["positions"]:
                # The risk specialist is a stub; show what the portfolio agent already knows.
                status.update(label="Checking how concentrated your portfolio is…")
                portfolio = portfolio_health.run(user)

            status.update(label="Answer ready", state="complete")
        except Exception:
            logger.exception("Chat turn failed")
            status.update(label="Something went wrong", state="error")
            return {"kind": "error"}

    return {
        "kind": "answer",
        "agent": result.agent,
        "confidence": result.confidence,
        "fallback": result.fallback,
        "response": response,
        "portfolio": portfolio,
        "models": llm.used_models(),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _typewriter(text: str):
    for piece in re.split(r"(\s+)", ui.md_safe(text)):
        yield piece
        if piece.strip():
            time.sleep(TYPEWRITER_DELAY_S)


def _text(text: str, animate: bool) -> None:
    if not text:
        return
    if animate:
        st.write_stream(_typewriter(text))
    else:
        st.markdown(ui.md_safe(text))


def _models_label(models) -> str:
    return ", ".join(llm.format_label(p, m) for p, m in models) if models else "no AI (local fallback)"


def _render_portfolio(response: dict, animate: bool) -> None:
    for warning in response.get("data_warnings", []):
        ui.render(ui.banner(warning))
    _text(response.get("narrative") or (response.get("observations") or [{}])[0].get("text", ""), animate)
    conc = response.get("concentration_risk", {})
    has_positions = bool(response.get("positions"))
    ui.render(ui.risk_badge(conc.get("flag") if has_positions else None, ui.risk_sentence(conc)))
    ui.render(ui.meta_line("📊 The full breakdown is in the Portfolio Analysis panel."))


def _render_market(response: dict, animate: bool) -> None:
    if not response.get("data_available", True):
        ui.render(ui.banner(response.get("summary", "Market data is unavailable right now.")))
        return
    cards = []
    for t in response.get("tickers", []):
        if "error" in t:
            cards.append(ui.banner(f"We couldn't find market data for {t.get('ticker')}."))
        else:
            cards.append(ui.stock_card(t))
    cards += [ui.index_card(i) for i in response.get("indices", []) if "error" not in i]
    if cards:
        ui.render("".join(cards))
    _text(response.get("summary", ""), animate)


def _render_calculator(response: dict, animate: bool) -> None:
    calc = response.get("calculation")
    inputs, result = response.get("inputs", {}), response.get("result", {})
    if "error" in response or not result:
        ui.render(ui.amber_card("I need a bit more detail",
                                response.get("summary", "Please include an amount, a rate and a time period."),
                                icon="🧮"))
        return

    rate = f"{inputs.get('annual_rate_pct', 0):g}% a year"
    years = f"{inputs.get('period_years')} years"
    if calc == "dca_future_value":
        card = ui.big_number_card(
            "You could have", ui.money(result["future_value"]),
            f"You put in {ui.money(result['total_contributed'])} and earn "
            f"{ui.money(result['total_interest_earned'])} in growth.",
            [f"{ui.money(inputs.get('contribution'))} {inputs.get('frequency', 'monthly')}", rate, years])
    elif calc == "lump_sum_future_value":
        card = ui.big_number_card(
            "Your investment could grow to", ui.money(result["future_value"]),
            f"That's {ui.money(result['total_gain'])} of growth ({result.get('return_pct', 0):.0f}%).",
            [f"{ui.money(inputs.get('principal'))} once", rate, years])
    elif calc == "mortgage_payment":
        card = ui.big_number_card(
            "Monthly payment", ui.money(result["monthly_payment"], cents=True),
            f"Over the loan you pay {ui.money(result['total_paid'])}, "
            f"including {ui.money(result['total_interest'])} interest.",
            [f"{ui.money(inputs.get('loan_amount'))} loan", rate, years])
    elif calc == "fx_conversion":
        card = ui.big_number_card(
            "Converted amount", f"{result['converted_amount']:,.2f} {inputs.get('to_currency', '')}",
            f"At an exchange rate of {result.get('exchange_rate')}.",
            [f"{inputs.get('amount'):,} {inputs.get('from_currency', '')}"])
    else:
        card = ui.kv_list(result)
    ui.render(card)

    series = charts.growth_series(response)
    if series:
        st.plotly_chart(charts.growth_chart(*series), width="stretch", config=charts.CONFIG)
    _text(response.get("summary", ""), animate=False)


def _render_stub(agent: str, output: dict) -> None:
    name = AGENT_NAMES.get(agent, agent.replace("_", " ").title())
    if agent == "general_query":
        ui.render(ui.info_card("Here's what I can help with",
                               "Checking your portfolio's health, looking up any stock (price, P/E, "
                               "market cap), and investment calculations like monthly saving or a mortgage."))
        return
    ui.render(ui.coming_soon_card(
        f"The {name} is on its way",
        f"{COMING_SOON.get(agent, 'This specialist is being built.')} "
        "I understood your question. This part of the product just isn't live yet."))
    portfolio = output.get("portfolio")
    if portfolio:
        st.markdown("**Here's what I can already tell you about your risk:**")
        conc = portfolio.get("concentration_risk", {})
        ui.render(ui.risk_badge(conc.get("flag") if portfolio.get("positions") else None,
                                ui.risk_sentence(conc)))
        for o in portfolio.get("observations", [])[:2]:
            ui.render(ui.insight(o.get("text", ""), o.get("severity", "info")))


def render_output(output: dict, animate: bool = False) -> None:
    kind = output.get("kind")
    if kind == "too_long":
        ui.render(ui.amber_card("That message is a bit long", output["message"], icon="✂️"))
        return
    if kind == "blocked":
        ui.render(ui.amber_card("I can't help with that", output.get("message") or "", icon="🛡️"))
        return
    if kind == "error":
        ui.render(ui.amber_card("Something went wrong on our side",
                                "Sorry about that. Please try again in a moment.", icon="🔧"))
        return

    agent = output.get("agent", "")
    response = output.get("response", {})
    if response.get("status") == "error":
        ui.render(ui.amber_card("Something went wrong on our side",
                                response.get("message", "Please try again."), icon="🔧"))
    elif agent == "portfolio_health":
        _render_portfolio(response, animate)
    elif agent == "market_research":
        _render_market(response, animate)
    elif agent == "financial_calculator":
        _render_calculator(response, animate)
    elif response.get("status") == "not_implemented" or agent in AGENT_NAMES:
        _render_stub(agent, output)
    else:
        ui.render(ui.kv_list(response) or ui.info_card("Answer", "No details returned.", icon="ℹ️"))

    if response.get("disclaimer") and agent != "general_query":
        ui.render(ui.disclaimer(response["disclaimer"]))
    confidence = output.get("confidence") or 0
    ui.render(ui.meta_line(
        f"{AGENT_NAMES.get(agent, agent)} · {confidence:.0%} confident · {_models_label(output.get('models'))}"
    ))
    with st.expander("Technical details"):
        st.json({k: v for k, v in output.items() if k != "kind"}, expanded=False)


def _plain_text(output: dict) -> str:
    """Short text version of an answer, kept alongside the full output."""
    if output.get("kind") in ("too_long", "blocked"):
        return output.get("message") or ""
    response = output.get("response") or {}
    return response.get("narrative") or response.get("summary") or response.get("message") or ""


# ---------------------------------------------------------------------------
# Card
# ---------------------------------------------------------------------------

def init_state() -> None:
    for key, default in (("messages", []), ("prior_turns", []), ("last_agent", None), ("last_models", [])):
        if key not in st.session_state:
            st.session_state[key] = default


def render_card(user: dict) -> None:
    init_state()
    ui.render(ui.card_title("🤖 AI Portfolio Advisor", "Ask anything in plain English."))

    pending = None
    with st.container(key="chips"):
        cols = st.columns(2)
        for i, (label, query) in enumerate(QUICK_QUESTIONS):
            if cols[i % 2].button(label, key=f"chip_{i}", width="stretch"):
                pending = query

    history = st.container(height=560, key="chat_history", autoscroll=True)
    with history:
        if not st.session_state.messages:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(WELCOME)
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "🧑"):
                if msg["role"] == "user":
                    st.markdown(ui.md_safe(msg["content"]))
                else:
                    render_output(msg["output"], animate=False)

    typed = st.chat_input("Ask about your portfolio, a stock, or a calculation…", key="chat_input")
    query = typed or pending
    if not query:
        return

    too_long = safety.is_query_too_long(query)
    shown = query.strip()[:200] + "…" if too_long else query
    with history:
        with st.chat_message("user", avatar="🧑"):
            st.markdown(ui.md_safe(shown))
        with st.chat_message("assistant", avatar="🤖"):
            output = run_turn(query, user, st.session_state.prior_turns)
            render_output(output, animate=True)

    st.session_state.messages.append({"role": "user", "content": shown})
    st.session_state.messages.append({"role": "assistant", "content": _plain_text(output), "output": output})

    if output["kind"] == "too_long":
        return  # never kept as follow-up context

    if output.get("models"):
        st.session_state.last_models = output["models"]
    if output.get("agent") == "portfolio_health":
        st.session_state.analysis = {"response": output["response"],
                                     "signature": analysis_ui.signature(user)}

    # Same topic → keep context; topic switch → reset (prevents entity bleed).
    agent = output.get("agent")
    if agent == st.session_state.get("last_agent"):
        st.session_state.prior_turns.append(query)
        st.session_state.prior_turns = st.session_state.prior_turns[-5:]
    else:
        st.session_state.prior_turns = [query]
    st.session_state.last_agent = agent
