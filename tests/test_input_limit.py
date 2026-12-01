"""
User input is capped at MAX_QUERY_CHARS in both entry points (FastAPI and the
Streamlit app), and oversized input is rejected BEFORE the safety check runs.
No API keys or network needed.
"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.main as main
import src.safety as safety
from src.safety import MAX_QUERY_CHARS, QUERY_TOO_LONG_MESSAGE, SafetyVerdict, is_query_too_long

APP_PATH = str(Path(__file__).parent.parent / "app.py")
TOO_LONG = "a" * (MAX_QUERY_CHARS + 1)


def _fail_if_called(*args, **kwargs):
    raise AssertionError("safety check must not run for oversized input")


def test_limit_is_2000_characters():
    assert MAX_QUERY_CHARS == 2000
    assert not is_query_too_long("a" * 2000)
    assert is_query_too_long("a" * 2001)
    # Surrounding whitespace doesn't count against the limit.
    assert not is_query_too_long("   " + "a" * 2000 + "\n\n")


# ---------------------------------------------------------------------------
# FastAPI
# ---------------------------------------------------------------------------

def test_api_rejects_too_long_query_before_safety_check(monkeypatch):
    monkeypatch.setattr(main, "safety_check", _fail_if_called)
    client = TestClient(main.app)

    resp = client.post("/query", json={"query": TOO_LONG})

    assert resp.status_code == 400
    assert resp.json()["detail"] == QUERY_TOO_LONG_MESSAGE
    assert "too long" in resp.json()["detail"]


def test_api_accepts_query_at_the_limit(monkeypatch):
    # Stub the guard to block so the stream ends without any LLM/network call.
    calls = []

    def fake_check(query):
        calls.append(len(query))
        return SafetyVerdict(blocked=True, category="fraud", reason="test", message="blocked")

    monkeypatch.setattr(main, "safety_check", fake_check)
    client = TestClient(main.app)

    resp = client.post("/query", json={"query": "a" * MAX_QUERY_CHARS})

    assert resp.status_code == 200
    assert "event: blocked" in resp.text
    assert calls == [MAX_QUERY_CHARS]


# ---------------------------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------------------------

@pytest.fixture
def app_test(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import dotenv

    # Keep a local .env from leaking real keys into the test process.
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    # The UI calls safety.check through the module, so this patch applies.
    monkeypatch.setattr(safety, "check", _fail_if_called)
    # No network: stub the live prices shown in the holdings table.
    import src.ui.portfolio as portfolio_ui
    monkeypatch.setattr(portfolio_ui, "fetch_prices", lambda tickers: {t: None for t in tickers})
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def test_streamlit_shows_friendly_error_for_too_long_query(app_test):
    import html

    at = app_test
    assert not at.exception

    at.chat_input[0].set_value(TOO_LONG).run()

    assert not at.exception, at.exception  # would include the AssertionError above
    cards = [h.value for h in at.chat_message[-1].get("html")]
    assert any(html.escape(QUERY_TOO_LONG_MESSAGE) in c for c in cards)
    assert at.session_state.messages[-1]["output"]["kind"] == "too_long"
    # The oversized text isn't kept as follow-up context or echoed in full.
    assert at.session_state.prior_turns == []
    assert all(len(m["content"]) <= 201 for m in at.session_state.messages)
