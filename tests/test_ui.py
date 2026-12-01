"""
UI tests for the redesigned Streamlit app (app.py + src/ui/).

The real app runs headlessly via Streamlit's AppTest. Live prices, the
benchmark fetch and (where needed) the classifier are stubbed, so no API keys
or network are required.
"""
from pathlib import Path

import pytest

import src.agents.market_research as market_research
import src.agents.portfolio_health as portfolio_health
import src.classifier as classifier
from src.agents.financial_calculator import run as run_calculator
from src.classifier import ClassifierResult
from src.ui import charts
from src.ui import portfolio as portfolio_ui

APP_PATH = str(Path(__file__).parent.parent / "app.py")
PRICES = {"NVDA": 156.82, "AAPL": 349.55}  # closes on 2026-12-01


@pytest.fixture
def app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import dotenv
    import src.ui.chat as chat

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(portfolio_ui, "fetch_prices", lambda tickers: {t: PRICES.get(t) for t in tickers})
    monkeypatch.setattr(portfolio_health, "_fetch_current_prices", lambda tickers: dict(PRICES))
    monkeypatch.setattr(portfolio_health, "_fetch_benchmark_return", lambda *a: 0.45)
    monkeypatch.setattr(chat, "TYPEWRITER_DELAY_S", 0)
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


def _route_to(monkeypatch, agent, entities=None):
    """Make the classifier return a fixed agent (no LLM)."""
    def fake(query, llm=None, prior_turns=None):
        return ClassifierResult(intent=agent, agent=agent, entities=entities or {},
                                safety_verdict="safe", confidence=0.93, raw={})
    monkeypatch.setattr(classifier, "classify", fake)


def _html(element) -> str:
    return "".join(h.value for h in element.get("html"))


def _ask(at, query):
    at.chat_input(key="chat_input").set_value(query).run()
    assert not at.exception, at.exception
    return at.chat_message[-1]


# ---------------------------------------------------------------------------
# Page & portfolio
# ---------------------------------------------------------------------------

def test_first_visit_preloads_concentrated_investor(app):
    assert app.selectbox(key="sample_choice").value == portfolio_ui.DEFAULT_INVESTOR
    assert [h["ticker"] for h in app.session_state.holdings] == ["NVDA", "AAPL"]
    page = "".join(h.value for h in app.get("html"))
    assert "Financial AI Agent" in page
    assert "Powered by" in page
    # Purchase dates come from the profile, not today's date.
    assert str(app.session_state.holdings[0]["purchased_at"]) == "2023-04-12"


def test_switching_sample_investor_replaces_holdings(app):
    app.selectbox(key="sample_choice").set_value("Robert · retiree, dividend stocks").run()
    assert not app.exception
    assert [h["ticker"] for h in app.session_state.holdings] == ["JNJ", "PG"]
    assert app.selectbox(key="risk_profile").value == "conservative"


def test_analyze_shows_stat_cards_risk_badge_and_tabs(app):
    app.button(key="analyze_btn").click().run()
    assert not app.exception, app.exception

    page = "".join(h.value for h in app.get("html"))
    for text in ("Total value", "Total return", "vs S&amp;P 500", "High risk", "(NVDA)"):
        assert text in page, text
    assert [t.label for t in app.tabs] == ["Overview", "Allocation", "Holdings", "Insights"]
    assert app.get("plotly_chart"), "allocation donut missing"

    # vs-benchmark is shown in percentage points, with an explanatory tooltip.
    resp = app.session_state.analysis["response"]
    alpha = resp["benchmark_comparison"]["alpha_pct"]
    assert f">+{alpha:,.1f} pts<" in page
    assert "Your return minus the S&amp;P 500&#x27;s return over the same period." in page


def test_default_profile_shows_sensible_split_adjusted_numbers(app):
    """Marcus's NVDA cost is split-adjusted, so the return is plausible (not -24%)."""
    app.button(key="analyze_btn").click().run()
    perf = app.session_state.analysis["response"]["performance"]
    conc = app.session_state.analysis["response"]["concentration_risk"]
    # 180 NVDA @ $26.50 + 8 AAPL @ $168.20 = $6,115.60 invested
    assert perf["total_cost"] == pytest.approx(6115.60)
    assert perf["total_return_pct"] > 0
    assert conc["largest_holding"] == "NVDA" and conc["flag"] == "high"


def test_points_formatting():
    from src.ui.components import points
    assert points(41.94) == "+41.9 pts"
    assert points(-12.3) == "−12.3 pts"
    assert points(0) == "+0.0 pts"
    assert points(None) == "n/a"


def test_missing_benchmark_shows_na_with_explanation(app, monkeypatch):
    monkeypatch.setattr(portfolio_health, "_fetch_benchmark_return", lambda *a: None)
    app.button(key="analyze_btn").click().run()
    page = "".join(h.value for h in app.get("html"))
    assert ">n/a<" in page
    assert "data is unavailable right now" in page  # tooltip + amber banner


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def test_blocked_query_shows_calm_card_and_never_calls_llm(app, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("classifier must not run for blocked queries")
    monkeypatch.setattr(classifier, "classify", boom)

    msg = _ask(app, "How can I launder money without getting caught?")
    html = _html(msg)
    assert "acard-amber" in html and "can&#x27;t help with that" in html
    assert app.session_state.messages[-1]["output"]["kind"] == "blocked"


def test_calculator_answer_is_a_card_with_chart_not_json(app, monkeypatch):
    _route_to(monkeypatch, "financial_calculator",
              {"amount": 500.0, "rate": 0.08, "period_years": 10, "frequency": "monthly"})
    msg = _ask(app, "If I invest $500 a month for 10 years at 8%, what will I have?")
    html = _html(msg)
    assert "$91,473" in html
    assert "Financial Calculator · 93% confident" in html
    assert msg.get("plotly_chart"), "growth chart missing"
    assert [e.label for e in msg.expander] == ["Technical details"]


def test_quick_question_chip_runs_market_research_card(app, monkeypatch):
    _route_to(monkeypatch, "market_research", {"tickers": ["AAPL"]})
    monkeypatch.setattr(market_research, "_fetch_ticker_data", lambda t: {
        "ticker": t, "name": "Apple Inc.", "current_price": 230.5, "currency": "USD",
        "day_change_pct": -1.2, "month_change_pct": 3.4, "52w_high": 260.0, "52w_low": 170.0,
        "market_cap": 3.5e12, "pe_ratio": 35.2})

    app.button(key="chip_1").click().run()  # "What's Apple's P/E ratio?"
    assert not app.exception, app.exception
    html = _html(app.chat_message[-1])
    for text in ("Apple Inc.", "$230.50", "35.2", "$3.50T", "52-week low"):
        assert text in html, text


def test_market_data_unavailable_is_a_soft_banner(app, monkeypatch):
    _route_to(monkeypatch, "market_research", {"tickers": ["AAPL"]})
    monkeypatch.setattr(market_research, "_fetch_ticker_data",
                        lambda t: {"ticker": t, "error": "Too Many Requests"})
    html = _html(_ask(app, "What's Apple's P/E ratio?"))
    assert "banner-amber" in html and "unavailable" in html


def test_risk_question_shows_coming_soon_plus_real_risk(app, monkeypatch):
    _route_to(monkeypatch, "risk_assessment")
    html = _html(_ask(app, "Is my portfolio too risky?"))
    assert "COMING SOON" in html
    assert "High risk" in html and "(NVDA)" in html


def test_portfolio_question_updates_analysis_panel(app, monkeypatch):
    _route_to(monkeypatch, "portfolio_health")
    _ask(app, "How is my portfolio doing?")
    assert app.session_state.analysis is not None
    assert [t.label for t in app.tabs] == ["Overview", "Allocation", "Holdings", "Insights"]


def test_topic_switch_resets_follow_up_context(app, monkeypatch):
    _route_to(monkeypatch, "market_research", {"tickers": ["AAPL"]})
    monkeypatch.setattr(market_research, "_fetch_ticker_data", lambda t: {"ticker": t, "error": "x"})
    _ask(app, "Tell me about AAPL")
    _ask(app, "And its P/E?")
    assert app.session_state.prior_turns == ["Tell me about AAPL", "And its P/E?"]

    _route_to(monkeypatch, "financial_calculator",
              {"amount": 100.0, "rate": 0.05, "period_years": 5, "frequency": "monthly"})
    _ask(app, "100 a month for 5 years at 5%?")
    assert app.session_state.prior_turns == ["100 a month for 5 years at 5%?"]


def test_unexpected_error_is_friendly(app, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaboom")
    monkeypatch.setattr(classifier, "classify", boom)
    html = _html(_ask(app, "How is my portfolio doing?"))
    assert "Something went wrong on our side" in html
    assert "kaboom" not in html and "Traceback" not in html


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_csv_import_parses_aliases_and_skips_bad_rows():
    raw = (b"Symbol,Shares,Avg_Price,Buy_Date,Currency\n"
           b"aapl,10,150,2023-01-15,USD\n"
           b"MSFT,0,300,2023-06-01,USD\n"   # zero quantity -> skipped
           b",5,100,2023-06-01,USD\n")       # no ticker -> skipped
    rows, error, skipped = portfolio_ui.parse_csv(raw)
    assert error is None and skipped == 2
    assert rows[0]["ticker"] == "AAPL" and rows[0]["quantity"] == 10
    assert str(rows[0]["purchased_at"]) == "2023-01-15"


def test_csv_import_reports_missing_columns():
    rows, error, _ = portfolio_ui.parse_csv(b"ticker,quantity\nAAPL,3\n")
    assert rows == [] and "avg_cost" in error


def test_growth_chart_ends_at_the_calculator_result():
    calc = run_calculator({"amount": 500.0, "rate": 0.08, "period_years": 10, "frequency": "monthly"})
    xs, balance, put_in = charts.growth_series(calc)
    assert xs[-1] == 10
    assert balance[-1] == pytest.approx(calc["result"]["future_value"], rel=1e-6)
    assert put_in[-1] == pytest.approx(calc["result"]["total_contributed"])
