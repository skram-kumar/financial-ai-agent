"""
Skeleton test for the Portfolio Health agent.

Wire your agent import and remove the skip decorators.
"""
import pytest
from src.agents.portfolio_health import run



def test_portfolio_health_does_not_crash_on_empty_portfolio(load_user, mock_llm):
    """
    user_004 has no positions. Agent must not crash.
    """
    # from src.agents.portfolio_health import run  # noqa: ERA001

    user = load_user("usr_004")
    response = run(user, llm=mock_llm)  # noqa: F821

    assert response is not None
    assert "disclaimer" in response



def test_portfolio_health_flags_concentration(load_user, mock_llm, monkeypatch):
    """
    user_003 has ~60% in NVDA. Agent must surface this.

    Concentration is measured at current market value, so prices are pinned
    (closes on 2026-12-01) to keep this deterministic without network access.
    """
    import src.agents.portfolio_health as portfolio_health
    monkeypatch.setattr(portfolio_health, "_fetch_current_prices", lambda tickers: {
        "NVDA": 156.82, "VTI": 364.20, "VXUS": 80.72, "BND": 70.68, "AAPL": 349.55})
    monkeypatch.setattr(portfolio_health, "_fetch_benchmark_return", lambda *a: None)

    user = load_user("usr_003")
    response = run(user, llm=mock_llm)  # noqa: F821

    assert response["concentration_risk"]["flag"] in {"high", "warning"}
    assert response["concentration_risk"]["largest_holding"] == "NVDA"
    assert 55 <= response["concentration_risk"]["top_position_pct"] <= 70  # "~60%"



def test_portfolio_health_includes_disclaimer(load_user, mock_llm):
    user = load_user("usr_001")
    response = run(user, llm=mock_llm)  # noqa: F821
    assert response["disclaimer"]
    assert "not investment advice" in response["disclaimer"].lower()
