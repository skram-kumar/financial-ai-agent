"""
Central LLM access for the whole app.

    from src.llm import complete
    text = complete(messages, json_mode=True, temperature=0)

`messages` uses the OpenAI chat format: [{"role": "system"|"user"|"assistant", "content": str}].

Provider order (first provider with a non-empty key is tried first; on failure
we fall through to the next provider that has a key):

    GROQ_API_KEY   -> GROQ_MODEL   (default: openai/gpt-oss-120b)
    GEMINI_API_KEY -> GEMINI_MODEL (default: gemini-3.5-flash-lite)
    OPENAI_API_KEY -> OPENAI_MODEL (default: gpt-4o-mini)

Keys and model overrides are read from os.environ, then from st.secrets when
running under Streamlit. This module does NOT load .env itself — entrypoints
(app.py, src/main.py) do that, so tests can run keyless by unsetting env vars.

Model IDs live only in this file. Don't hardcode them anywhere else.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from functools import lru_cache
from typing import Callable

logger = logging.getLogger(__name__)

# (provider, key env var, model env var, default model) — order matters.
PROVIDERS: list[tuple[str, str, str, str]] = [
    ("groq",   "GROQ_API_KEY",   "GROQ_MODEL",   "openai/gpt-oss-120b"),
    ("gemini", "GEMINI_API_KEY", "GEMINI_MODEL", "gemini-3.5-flash-lite"),
    ("openai", "OPENAI_API_KEY", "OPENAI_MODEL", "gpt-4o-mini"),
]

# Reasoning models spend completion tokens on hidden reasoning before writing
# content; too small a budget returns empty content.
MIN_COMPLETION_TOKENS = 1024
REQUEST_TIMEOUT_S = 20.0
JSON_ONLY_SUFFIX = "\n\nRespond with a single valid JSON object only. No markdown, no prose."

# Small in-process cache so repeated identical prompts (e.g. the same quick-action
# button clicked twice in a demo) don't spend rate-limited requests.
_CACHE_TTL_S = 600
_CACHE_MAX = 128
_cache: dict[tuple, tuple[float, str, str, str]] = {}
_cache_lock = threading.Lock()

# Per-thread record of which provider/model answered (Streamlit runs each
# session's script on its own thread).
_local = threading.local()


class LLMError(RuntimeError):
    """All configured providers failed."""


class LLMNotConfiguredError(LLMError):
    """No API key is set for any provider."""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def _get_setting(name: str) -> str:
    """Read a setting from os.environ, then st.secrets (only if Streamlit is loaded)."""
    value = os.environ.get(name, "")
    if value and value.strip():
        return value.strip()
    if "streamlit" in sys.modules:
        try:
            import streamlit as st
            secret = st.secrets.get(name)
            if secret is not None and str(secret).strip():
                return str(secret).strip()
        except Exception:
            pass  # no secrets.toml, or not running inside `streamlit run`
    return ""


def available_providers() -> list[tuple[str, str]]:
    """[(provider, model), ...] for every provider that has a key, in priority order."""
    out = []
    for provider, key_var, model_var, default_model in PROVIDERS:
        if _get_setting(key_var):
            out.append((provider, _get_setting(model_var) or default_model))
    return out


def primary_model_label() -> str:
    """Label for the provider/model that will be tried first, e.g. 'Groq gpt-oss-120b'."""
    providers = available_providers()
    if not providers:
        return "no LLM configured"
    return format_label(*providers[0])


def format_label(provider: str, model: str) -> str:
    return f"{provider.capitalize()} {model.split('/')[-1]}"


# ---------------------------------------------------------------------------
# Usage tracking (for the UI badge)
# ---------------------------------------------------------------------------

def reset_usage() -> None:
    _local.used = []


def used_models() -> list[tuple[str, str]]:
    """Distinct (provider, model) pairs that answered since the last reset_usage()."""
    seen = []
    for pm in getattr(_local, "used", []):
        if pm not in seen:
            seen.append(pm)
    return seen


def _record(provider: str, model: str) -> None:
    if not hasattr(_local, "used"):
        _local.used = []
    _local.used.append((provider, model))


# ---------------------------------------------------------------------------
# Provider calls
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _groq_client(api_key: str):
    from groq import Groq
    # max_retries=1: on a 429 we'd rather fail over to the next provider quickly.
    return Groq(api_key=api_key, timeout=REQUEST_TIMEOUT_S, max_retries=1)


@lru_cache(maxsize=8)
def _gemini_client(api_key: str):
    from google import genai
    return genai.Client(api_key=api_key)


@lru_cache(maxsize=8)
def _openai_client(api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key, timeout=REQUEST_TIMEOUT_S, max_retries=1)


def _with_json_instruction(messages: list[dict]) -> list[dict]:
    msgs = [dict(m) for m in messages]
    msgs[-1]["content"] = f"{msgs[-1]['content']}{JSON_ONLY_SUFFIX}"
    return msgs


def _call_groq(model: str, messages: list[dict], json_mode: bool,
               temperature: float, max_tokens: int) -> str:
    import groq

    client = _groq_client(_get_setting("GROQ_API_KEY"))
    kwargs = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        max_completion_tokens=max(max_tokens, MIN_COMPLETION_TOKENS),
    )
    if "gpt-oss" in model:
        # Reasoning model: keep reasoning short, and don't send it back to us.
        kwargs["reasoning_effort"] = "low"
        kwargs["include_reasoning"] = False

    if json_mode:
        try:
            resp = client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs)
        except groq.BadRequestError as exc:
            # Model rejected JSON mode, or its output failed Groq's JSON validation.
            # Retry once asking for JSON in the prompt; the caller parses the text.
            logger.info("Groq JSON mode rejected (%s); retrying with prompt-only JSON", exc)
            kwargs["messages"] = _with_json_instruction(messages)
            resp = client.chat.completions.create(**kwargs)
    else:
        resp = client.chat.completions.create(**kwargs)

    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    if usage is not None:
        logger.info("Groq usage: prompt=%s completion=%s total=%s",
                    getattr(usage, "prompt_tokens", "?"),
                    getattr(usage, "completion_tokens", "?"),
                    getattr(usage, "total_tokens", "?"))
    content = (choice.message.content or "").strip()
    if not content:
        raise LLMError(f"Groq returned empty content (finish_reason={choice.finish_reason})")
    return content


def _call_gemini(model: str, messages: list[dict], json_mode: bool,
                 temperature: float, max_tokens: int) -> str:
    from google.genai import types

    client = _gemini_client(_get_setting("GEMINI_API_KEY"))
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages if m["role"] != "system"
    ]
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=temperature,
        # Thinking tokens count against this budget too.
        max_output_tokens=max(max_tokens, MIN_COMPLETION_TOKENS),
        response_mime_type="application/json" if json_mode else None,
    )
    resp = client.models.generate_content(model=model, contents=contents, config=config)
    content = (resp.text or "").strip()
    if not content:
        raise LLMError("Gemini returned empty content")
    return content


def _call_openai(model: str, messages: list[dict], json_mode: bool,
                 temperature: float, max_tokens: int) -> str:
    client = _openai_client(_get_setting("OPENAI_API_KEY"))
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(**kwargs)
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise LLMError("OpenAI returned empty content")
    return content


_CALLERS: dict[str, Callable[..., str]] = {
    "groq":   _call_groq,
    "gemini": _call_gemini,
    "openai": _call_openai,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def complete(
    messages: list[dict],
    *,
    json_mode: bool = False,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> str:
    """
    Run a chat completion against the first working provider and return the text.

    json_mode asks the provider for a JSON object; the caller still parses the
    returned string. Raises LLMNotConfiguredError if no key is set, LLMError if
    every configured provider fails.
    """
    providers = available_providers()
    if not providers:
        raise LLMNotConfiguredError(
            "No LLM API key found. Set GROQ_API_KEY (recommended), GEMINI_API_KEY, "
            "or OPENAI_API_KEY in .env or Streamlit secrets."
        )

    cache_key = (tuple((m["role"], m["content"]) for m in messages),
                 json_mode, temperature, max_tokens, tuple(providers))
    now = time.monotonic()
    with _cache_lock:
        hit = _cache.get(cache_key)
    if hit and now - hit[0] < _CACHE_TTL_S:
        _, text, provider, model = hit
        logger.info("LLM cache hit (%s/%s)", provider, model)
        _record(provider, model)
        return text

    errors = []
    for provider, model in providers:
        start = time.perf_counter()
        try:
            text = _CALLERS[provider](model, messages, json_mode, temperature, max_tokens)
        except Exception as exc:
            logger.warning("LLM provider %s/%s failed: %s: %s",
                           provider, model, type(exc).__name__, exc)
            errors.append(f"{provider}/{model}: {type(exc).__name__}: {exc}")
            continue

        logger.info("LLM answered by %s/%s in %.0f ms",
                    provider, model, (time.perf_counter() - start) * 1000)
        _record(provider, model)
        with _cache_lock:
            if len(_cache) >= _CACHE_MAX:
                _cache.pop(next(iter(_cache)))
            _cache[cache_key] = (now, text, provider, model)
        return text

    raise LLMError("All LLM providers failed: " + " | ".join(errors))


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
