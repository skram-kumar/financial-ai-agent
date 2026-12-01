"""
Tests for src/llm.py — provider selection, fallback, and per-provider params.
No network: SDK clients are replaced with mocks.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from src import llm

KEY_VARS = ["GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY",
            "GROQ_MODEL", "GEMINI_MODEL", "OPENAI_MODEL"]

MESSAGES = [
    {"role": "system", "content": "You are a classifier."},
    {"role": "user", "content": "hello"},
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    # Keep st.secrets out of the picture even if streamlit was imported elsewhere.
    monkeypatch.delitem(__import__("sys").modules, "streamlit", raising=False)
    llm.clear_cache()
    llm.reset_usage()
    for factory in (llm._groq_client, llm._gemini_client, llm._openai_client):
        factory.cache_clear()
    yield
    llm.clear_cache()


def _fake_callers(monkeypatch, behaviour: dict):
    """behaviour: provider -> str (returned) or Exception (raised). Records call order."""
    calls = []

    def make(provider):
        def _call(model, messages, json_mode, temperature, max_tokens):
            calls.append((provider, model))
            result = behaviour[provider]
            if isinstance(result, Exception):
                raise result
            return result
        return _call

    monkeypatch.setattr(llm, "_CALLERS", {p: make(p) for p in ("groq", "gemini", "openai")})
    return calls


def _chat_response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                 finish_reason=finish_reason)],
        usage=None,
    )


# ---------------------------------------------------------------------------
# Provider selection
# ---------------------------------------------------------------------------

def test_no_keys_raises_clear_error():
    with pytest.raises(llm.LLMNotConfiguredError, match="GROQ_API_KEY"):
        llm.complete(MESSAGES)


def test_groq_wins_when_all_keys_set(monkeypatch):
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.setenv(var, "test-key")
    calls = _fake_callers(monkeypatch, {"groq": "from groq", "gemini": "x", "openai": "x"})

    assert llm.complete(MESSAGES) == "from groq"
    assert calls == [("groq", "openai/gpt-oss-120b")]
    assert llm.used_models() == [("groq", "openai/gpt-oss-120b")]


def test_order_is_groq_gemini_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert [p for p, _ in llm.available_providers()] == ["gemini", "openai"]
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert [p for p, _ in llm.available_providers()] == ["groq", "gemini", "openai"]


def test_blank_key_is_ignored(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert llm.available_providers() == [("openai", "gpt-4o-mini")]


def test_model_override_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    assert llm.available_providers() == [("groq", "openai/gpt-oss-20b")]
    assert llm.primary_model_label() == "Groq gpt-oss-20b"


def test_falls_back_to_next_provider_on_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    calls = _fake_callers(monkeypatch, {
        "groq": RuntimeError("429 rate limit"), "gemini": "from gemini", "openai": "x"})

    assert llm.complete(MESSAGES) == "from gemini"
    assert [p for p, _ in calls] == ["groq", "gemini"]
    assert llm.used_models() == [("gemini", "gemini-3.5-flash-lite")]


def test_all_providers_fail_raises(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    _fake_callers(monkeypatch, {
        "groq": RuntimeError("boom"), "gemini": "x", "openai": RuntimeError("down")})
    with pytest.raises(llm.LLMError, match="groq.*openai"):
        llm.complete(MESSAGES)


def test_identical_calls_are_cached(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    calls = _fake_callers(monkeypatch, {"groq": "cached", "gemini": "x", "openai": "x"})
    assert llm.complete(MESSAGES) == "cached"
    assert llm.complete(MESSAGES) == "cached"
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Per-provider request shape (mocked SDK clients)
# ---------------------------------------------------------------------------

def test_groq_request_uses_reasoning_params_and_json_mode(monkeypatch):
    import groq
    monkeypatch.setenv("GROQ_API_KEY", "k")
    client = MagicMock()
    client.chat.completions.create.return_value = _chat_response('{"ok": true}')
    monkeypatch.setattr(groq, "Groq", MagicMock(return_value=client))

    assert llm.complete(MESSAGES, json_mode=True, temperature=0, max_tokens=256) == '{"ok": true}'

    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "openai/gpt-oss-120b"
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["max_completion_tokens"] >= 1024   # floor applied for reasoning models
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["temperature"] == 0


def test_groq_json_mode_rejected_retries_with_prompt(monkeypatch):
    import groq
    monkeypatch.setenv("GROQ_API_KEY", "k")
    bad = groq.BadRequestError(
        "response_format not supported",
        response=httpx.Response(400, request=httpx.Request("POST", "https://api.groq.com")),
        body=None,
    )
    client = MagicMock()
    client.chat.completions.create.side_effect = [bad, _chat_response('{"ok": 1}')]
    monkeypatch.setattr(groq, "Groq", MagicMock(return_value=client))

    assert llm.complete(MESSAGES, json_mode=True) == '{"ok": 1}'
    retry = client.chat.completions.create.call_args_list[1].kwargs
    assert "response_format" not in retry
    assert "JSON" in retry["messages"][-1]["content"]
    assert MESSAGES[-1]["content"] == "hello"  # caller's list not mutated


def test_groq_empty_content_falls_through(monkeypatch):
    import groq
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    client = MagicMock()
    client.chat.completions.create.return_value = _chat_response("", finish_reason="length")
    monkeypatch.setattr(groq, "Groq", MagicMock(return_value=client))
    calls = []
    monkeypatch.setitem(llm._CALLERS, "openai",
                        lambda *a: calls.append("openai") or "from openai")

    assert llm.complete(MESSAGES) == "from openai"
    assert calls == ["openai"]


def test_gemini_uses_system_instruction_and_json_mime(monkeypatch):
    from google import genai
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(text='{"a": 1}')
    monkeypatch.setattr(genai, "Client", MagicMock(return_value=client))

    assert llm.complete(MESSAGES, json_mode=True, temperature=0) == '{"a": 1}'

    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == "gemini-3.5-flash-lite"
    assert kwargs["config"].system_instruction == "You are a classifier."
    assert kwargs["config"].response_mime_type == "application/json"
    # System prompt is not pasted into the user contents.
    texts = [p.text for c in kwargs["contents"] for p in c.parts]
    assert texts == ["hello"]
