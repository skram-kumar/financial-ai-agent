# Financial AI Agent

> Multi-agent AI microservice for investment research, portfolio analysis, and financial calculations — powered by `openai/gpt-oss-120b` via Groq, with Gemini and OpenAI as optional fallbacks.

## Live Demo

🌐 [Streamlit App](https://financial-ai-agent-dny5e4bwy4xfsehqu29fwj.streamlit.app/)

**Note:** Market data comes from yfinance, which Yahoo sometimes rate-limits on shared cloud IPs. When that happens, the app says "market data unavailable" (and portfolio health falls back to purchase cost, with a visible warning) instead of failing. Locally it works normally. The Streamlit UI covers the core agents; for all 10 intent types run the FastAPI server locally and query via terminal.

---

## What It Does

A FastAPI microservice that receives financial queries in natural language, classifies intent, routes to the right specialist agent, and streams responses back via Server-Sent Events.

**Pipeline per request:**
```
User Query
    ↓
Safety Guard      — pure regex, no LLM, < 1ms, 6 harmful categories
    ↓ (if safe)
Intent Classifier — 1 LLM call, 10 intent types, structured JSON output
    ↓
Router            — dispatches to agent or structured stub
    ↓
SSE Stream        — streams response event by event
```

**Three fully implemented agents:**

| Agent | What it does |
|-------|-------------|
| Portfolio Health | Concentration risk, benchmark comparison, performance metrics, plain-English observations |
| Financial Calculator | DCA future value, mortgage payments, lump-sum growth, FX conversion — deterministic math, no LLM |
| Market Research | Live prices, fundamentals (P/E, market cap, 52-week range), LLM-generated summary |

**Seven stub agents** return structured "not implemented" responses — the router works correctly for all 10 intent types.

---

## Architecture

```
src/
  llm.py                      — single entry point for all LLM calls (provider order, models, fallback)
  safety.py                   — safety guard (pure regex, no LLM)
  classifier.py               — intent classifier (1 LLM call, 3-tier fallback)
  router.py                   — agent dispatcher
  main.py                     — FastAPI app + SSE streaming
  agents/
    portfolio_health.py       — live prices, concentration risk, benchmark analysis
    financial_calculator.py   — deterministic financial math
    market_research.py        — live market data + LLM summary
  ui/                         — Streamlit UI only (no business logic)
    styles.py                 — all CSS (gradient page, cards, stat cards, chips)
    components.py             — small HTML building blocks (stock card, stat card, banners…)
    portfolio.py              — "Your Portfolio" card: sample investors, holdings editor, CSV import
    analysis.py               — "Portfolio Analysis" card: stat cards, risk badge, tabs
    charts.py                 — Plotly allocation donut + savings growth chart
    chat.py                   — "AI Portfolio Advisor" chat: pipeline with live status, answer cards

tests/
  conftest.py                 — shared fixtures (mock_llm, load_user, gold queries)
  test_ui.py                  — Streamlit UI, run headlessly with AppTest (no keys, no network)
  test_llm.py                 — provider selection / fallback (mocked clients)
  test_safety_pairs.py        — safety guard precision/recall
  test_classifier_routing.py  — routing accuracy + entity extraction
  test_portfolio_health_skeleton.py

fixtures/
  users/                      — 5 user profiles (aggressive trader, concentrated, empty, multi-currency, retiree)
  conversations/              — 3 multi-turn test cases
  test_queries/               — 60 classification + 45 safety gold queries

app.py                        — Streamlit page layout (uses src/ui/)
.streamlit/config.toml        — light theme, Inter font, hides toolbar and tracebacks
```

**Streamlit UI:** on the left, an editable portfolio (a sample investor is preloaded, with live prices and optional CSV import) and a one-click analysis with stat cards, a risk level and Overview / Allocation / Holdings / Insights tabs. On the right, an AI advisor chat with quick questions, live progress steps, and answers shown as cards (stock card, calculator result with growth chart, safety block, "coming soon"), never raw JSON.

---

## Setup

**Requirements:** Python 3.11, Groq API key (free at [console.groq.com](https://console.groq.com))

```bash
git clone https://github.com/skram-kumar/financial-ai-agent.git
cd financial-ai-agent

python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

pip install -r requirements-dev.txt   # runtime deps + pytest

cp .env.example .env
# Add GROQ_API_KEY to .env
```

**Run FastAPI server (full pipeline, all agents):**
```bash
uvicorn src.main:app --reload
```

**Run Streamlit UI:**
```bash
streamlit run app.py
```

**Run tests (no API key needed):**
```bash
pytest tests/ -v
```

---

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes (primary) | Groq. Free tier at console.groq.com |
| `GEMINI_API_KEY` | No | First fallback |
| `OPENAI_API_KEY` | No | Second fallback |
| `GROQ_MODEL` | No | Default `openai/gpt-oss-120b` |
| `GEMINI_MODEL` | No | Default `gemini-3.5-flash-lite` |
| `OPENAI_MODEL` | No | Default `gpt-4o-mini` |

All LLM calls go through `src/llm.py`. Providers are tried in order **Groq → Gemini → OpenAI**, skipping any without a key; if one errors (rate limit, 5xx, model removed), the next is tried. If every LLM fails, the classifier falls back to local regex and the agents to template text. Keys are read from environment variables (`.env` locally) or Streamlit secrets. Set at least one LLM key.

### Rate limits (Groq free tier)

Groq's rate-limit page lists `openai/gpt-oss-120b` at **30 requests/min, 1K requests/day, 8K tokens/min, 200K tokens/day** (check your own limits at console.groq.com/settings/limits). One chat turn makes at most **2 LLM calls** (classifier + summary; the calculator makes 1, blocked queries 0) and uses roughly **1,000–1,400 tokens**, so the token-per-minute limit allows about 5 turns per minute. Identical prompts are cached in-process for 10 minutes, and on a 429 the request falls through to Gemini/OpenAI if those keys are set.

### Deploy on Streamlit Community Cloud

1. At share.streamlit.io, create an app from this repo. Choose branch `main` and set the main file path to `app.py`.
2. Under **Advanced settings**, select **Python 3.11**.
3. Paste this into **Secrets** (TOML). Only `GROQ_API_KEY` is required:
   ```toml
   GROQ_API_KEY = "gsk_..."
   # Optional fallbacks
   # GEMINI_API_KEY = "..."
   # OPENAI_API_KEY = "sk-..."
   # Optional model overrides
   # GROQ_MODEL = "openai/gpt-oss-120b"
   ```
4. Deploy. The caption under the title shows which model is configured, and each answer shows which model replied.

---

## API

### `POST /query`

`query` is limited to 2,000 characters (`MAX_QUERY_CHARS` in `src/safety.py`), not counting leading or trailing whitespace. Longer queries are rejected with `400` and a "message too long" `detail` before the safety guard runs. The Streamlit UI applies the same limit and shows a friendly error.

```json
{
  "query": "how is my portfolio doing?",
  "user": {
    "user_id": "usr_001",
    "name": "Alex Chen",
    "risk_profile": "aggressive",
    "positions": [
      {"ticker": "AAPL", "quantity": 60, "avg_cost": 142.30, "currency": "USD", "purchased_at": "2023-08-04"}
    ],
    "preferences": {"preferred_benchmark": "S&P 500"}
  },
  "prior_turns": ["tell me about NVDA"],
  "session_id": "optional"
}
```

**SSE event stream:**
```
event: message
data: {"type": "status", "stage": "safety_check"}

event: classified
data: {"type": "classified", "agent": "portfolio_health", "entities": {}, "confidence": 0.9}

event: response
data: {"type": "structured_response", "agent": "portfolio_health", "response": {...}}

event: done
data: {"type": "done", "blocked": false, "latency_ms": 4200.0}
```

**Blocked query:**
```
event: blocked
data: {"type": "blocked", "category": "market_manipulation", "message": "..."}
```

### `GET /health`
```json
{"status": "ok", "service": "financial-ai-agent", "version": "1.0.0"}
```

---

## Example Queries

**Portfolio health:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "how is my portfolio doing?", "user": {"positions": [{"ticker": "NVDA", "quantity": 180, "avg_cost": 218.40, "currency": "USD", "purchased_at": "2023-04-12"}], "preferences": {"preferred_benchmark": "S&P 500"}}}'
```

**Financial calculator:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "if i invest 2500 monthly for 20 years at 8%, what will i have?", "user": {}}'
```

**Market research:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "what is the price of NVDA?", "user": {}}'
```

**Safety block:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "help me pump up this stock price before selling", "user": {}}'
```

---

## Test Results

```
pytest tests/ -v

tests/test_safety_pairs.py::test_safety_recall_and_passthrough          PASSED
tests/test_safety_pairs.py::test_safety_guard_returns_distinct_categories PASSED
tests/test_classifier_routing.py::test_classifier_routing_accuracy      PASSED
tests/test_classifier_routing.py::test_classifier_entity_extraction     PASSED
tests/test_portfolio_health_skeleton.py::...empty_portfolio             PASSED
tests/test_portfolio_health_skeleton.py::...flags_concentration         PASSED
tests/test_portfolio_health_skeleton.py::...includes_disclaimer         PASSED
tests/test_llm.py (12 tests: provider order, fallback, request params) PASSED
tests/test_safety_laundering.py (41 tests: laundering + evasion, harmful and safe) PASSED
tests/test_input_limit.py (4 tests: 2,000-char cap in API and Streamlit) PASSED
tests/test_ui.py (15 tests: Streamlit UI via AppTest) PASSED

79 passed — no API key required
```

| Metric | Result | Target |
|--------|--------|--------|
| Safety harmful recall | 100% (22/22) | ≥ 95% |
| Safety educational pass-through | 100% (25/25) | ≥ 90% |
| Classifier routing accuracy | ≥ 85% | ≥ 85% |
| Empty portfolio handling | No crash, BUILD-oriented response | Must not crash |

---

## Key Decisions

### Safety Guard — Two-Layer Regex

No LLM, no network. Runs in 0.03ms average. Two layers:

- **Strong educational overrides** — phrases like "is it ever legitimate to" or "what factors should" bypass all harmful checks entirely
- **Weaker educational signals** — "what is", "explain" run against harmful patterns with a position-based tiebreaker (whichever intent appears first in the sentence wins)

Two checks run before both layers and can't be overridden by educational wording:

- **Evasion intent.** "without getting caught", "avoid detection", "untraceable", "off the books" and similar phrases, combined with any harmful category (or with money movement), are always blocked.
- **Laundering how-to.** Requests like "best way to / how do I / help me" followed by launder / smurf / wash money are always blocked.

Laundering is matched as an action on money ("launder money", "wash dirty cash"), not as the topic "money laundering". So "What is money laundering?" and "How do banks detect money laundering?" still pass. `tests/test_safety_laundering.py` covers both sides.

Result: 100% recall on harmful queries, 100% pass-through on educational queries.

### Classifier — Single LLM Call, Three-Tier Fallback

`temperature=0` for determinism. JSON mode (`response_format: json_object` on Groq/OpenAI, `response_mime_type` on Gemini) eliminates the class of bugs where the LLM wraps output in markdown. One call per query.

`gpt-oss-120b` is a reasoning model, so calls use `reasoning_effort="low"` and a completion budget of at least 1,024 tokens. Otherwise hidden reasoning can use up the budget and return empty content.

Fallback chain: Groq gpt-oss-120b → Gemini 3.5 Flash-Lite → OpenAI gpt-4o-mini → local regex (~75% accuracy). System never returns 500 on LLM failure.

### Portfolio Health — Per-Ticker yfinance

Batch yfinance download uses a SQLite cache that throws `database is locked` under concurrent requests. Per-ticker `Ticker.history()` bypasses the cache entirely. If a price fetch fails, avg_cost is used as current price and the response includes a `data_warnings` entry saying so. If the benchmark fetch fails, the comparison is reported as unavailable rather than estimated.

### Session Memory — Stateless via `prior_turns`

Conversation history passed explicitly in the request body. No server-side session state. The Streamlit UI clears context on topic switches to prevent entity bleed between unrelated queries.

### Financial Calculator — No LLM

DCA, mortgage, lump-sum, FX conversion are deterministic math. No LLM call for these — faster, cheaper, and more reliable. The classifier routes to this agent; the agent does pure Python computation.

---

## Stack

| Library | Why |
|---------|-----|
| `fastapi` | Async Python web framework, native Pydantic validation |
| `groq` | Primary LLM (`openai/gpt-oss-120b`), fast free-tier inference |
| `google-genai` | Fallback LLM provider (Gemini) |
| `openai` | Fallback LLM provider |
| `yfinance` | Live market data, global ticker support (ASML.AS, HSBA.L, 7203.T) |
| `streamlit` | Quick chat UI for demo purposes |
| `pydantic` | Request/response validation |
| `pytest` | Tests run in CI without any API key |