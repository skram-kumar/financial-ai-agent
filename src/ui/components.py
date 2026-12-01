"""
Small HTML building blocks for the UI (styled by src/ui/styles.py).

Every value that comes from data, the LLM, or the user goes through esc()
before it is put into HTML.
"""

from __future__ import annotations

import html as _html
from typing import Iterable

import streamlit as st


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def esc(value) -> str:
    return _html.escape(str(value), quote=True)


def render(markup: str) -> None:
    st.html(markup)


def md_safe(text: str) -> str:
    """Escape '$' so Streamlit markdown doesn't treat '$5 ... $10' as LaTeX."""
    return str(text).replace("$", "\\$")


def money(value, cents: bool = False) -> str:
    if value is None:
        return "—"
    return f"${value:,.2f}" if cents else f"${value:,.0f}"


def compact_money(value) -> str:
    if value is None:
        return "—"
    for size, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(value) >= size:
            return f"${value / size:.2f}{suffix}"
    return f"${value:,.0f}"


def pct(value, signed: bool = True, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"


def points(value, digits: int = 1) -> str:
    """Difference between two percentages, e.g. '+41.9 pts' / '−12.3 pts' (true minus sign)."""
    if value is None:
        return "n/a"
    sign = "+" if value >= 0 else "−"
    return f"{sign}{abs(value):,.{digits}f} pts"


def arrow(value) -> str:
    if value is None:
        return ""
    return "▲" if value >= 0 else "▼"


def direction_class(value) -> str:
    return "" if value is None else ("up" if value >= 0 else "down")


# ---------------------------------------------------------------------------
# Page-level pieces
# ---------------------------------------------------------------------------

def hero(model_label: str) -> str:
    return (
        '<div class="hero">'
        "<h1>Financial AI Agent</h1>"
        "<p>Your AI-powered portfolio advisor — ask anything in plain English</p>"
        f'<span class="pill">⚡ Powered by {esc(model_label)}</span>'
        "</div>"
    )


HOW_IT_WORKS = [
    ("You ask", "Type a question in plain English, or tap one of the quick questions."),
    ("Safety check", "Requests for anything illegal or reckless are stopped before any AI sees them."),
    ("AI picks the right specialist", "The AI works out what you need and sends it to the right expert: portfolio, markets, or calculator."),
    ("Live answer", "The specialist uses live market data and explains the result in plain English."),
]


def how_it_works() -> str:
    steps = "".join(
        f'<div class="step"><span class="num">{i}</span>'
        f'<div class="t">{esc(title)}</div><div class="d">{esc(desc)}</div></div>'
        for i, (title, desc) in enumerate(HOW_IT_WORKS, start=1)
    )
    return f'<div class="steps">{steps}</div>'


def card_title(title: str, subtitle: str | None = None) -> str:
    sub = f'<p class="card-sub">{esc(subtitle)}</p>' if subtitle else ""
    return f'<p class="card-title">{esc(title)}</p>{sub}'


def section_label(text: str) -> str:
    return f'<p class="section-label">{esc(text)}</p>'


def banner(text: str, kind: str = "amber", icon: str = "📡") -> str:
    return f'<div class="banner banner-{kind}">{icon} {esc(text)}</div>'


def empty_state(icon: str, title: str, text: str) -> str:
    return (f'<div class="empty"><div class="big">{icon}</div>'
            f"<b>{esc(title)}</b><br>{esc(text)}</div>")


# ---------------------------------------------------------------------------
# Portfolio analysis
# ---------------------------------------------------------------------------

def stat_card(label: str, value: str, gradient: str,
              delta: str | None = None, delta_class: str = "", tip: str | None = None) -> str:
    tip_html = f'<span class="tip" title="{esc(tip)}">ⓘ</span>' if tip else ""
    delta_html = f'<span class="delta {delta_class}">{esc(delta)}</span>' if delta else ""
    return (f'<div class="stat {gradient}"><div class="label">{esc(label)}{tip_html}</div>'
            f'<div class="value">{esc(value)}</div>{delta_html}</div>')


def stat_row(cards: Iterable[str]) -> str:
    return f'<div class="stats">{"".join(cards)}</div>'


RISK_LABELS = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}


def risk_badge(flag: str | None, line: str) -> str:
    cls = flag if flag in RISK_LABELS else "none"
    label = RISK_LABELS.get(flag, "No holdings")
    return (f'<div class="risk"><span class="badge badge-{cls}">{label}</span>'
            f'<span class="txt">{esc(line)}</span></div>')


def risk_sentence(concentration: dict) -> str:
    flag = concentration.get("flag")
    ticker = concentration.get("largest_holding")
    top = concentration.get("top_position_pct") or 0
    if not ticker:
        return "Add some holdings to see how concentrated your portfolio is."
    if flag == "high":
        return f"{top:.0f}% of your money is in one stock ({ticker}). If it falls, your whole portfolio feels it."
    if flag == "medium":
        return f"{top:.0f}% of your money is in one stock ({ticker}). Worth keeping an eye on."
    return f"Your biggest holding ({ticker}) is {top:.0f}% of your money, so it's nicely spread out."


def insight(text: str, severity: str = "info") -> str:
    icon = "⚠️" if severity == "warning" else "💡"
    cls = "insight insight-warning" if severity == "warning" else "insight"
    return f'<div class="{cls}"><span class="ic">{icon}</span><p>{esc(text)}</p></div>'


def summary_table(rows: list[tuple[str, str]]) -> str:
    body = "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in rows)
    return f'<table class="sumtable">{body}</table>'


# ---------------------------------------------------------------------------
# Chat answer cards
# ---------------------------------------------------------------------------

def stock_card(t: dict) -> str:
    price = t.get("current_price")
    day = t.get("day_change_pct")
    month = t.get("month_change_pct")
    low, high = t.get("52w_low"), t.get("52w_high")
    pe = t.get("pe_ratio")

    range_html = ""
    if low is not None and high is not None and price is not None and high > low:
        pos = max(0.0, min(100.0, (price - low) / (high - low) * 100))
        range_html = (
            '<div class="range"><div class="bar">'
            f'<span class="dot" style="left:{pos:.1f}%"></span></div>'
            f'<div class="ends"><span>52-week low {money(low, True)}</span>'
            f"<span>high {money(high, True)}</span></div></div>"
        )
    month_html = (f' · <span class="chg {direction_class(month)}">{pct(month)} this month</span>'
                  if month is not None else "")
    return (
        '<div class="acard">'
        '<div class="stock-head">'
        f'<span class="stock-name">{esc(t.get("name") or t.get("ticker"))}</span>'
        f'<span class="stock-ticker">{esc(t.get("ticker"))}</span></div>'
        f'<div class="stock-price">{money(price, True)}</div>'
        f'<span class="chg {direction_class(day)}">{arrow(day)} {pct(day)} today</span>{month_html}'
        '<div class="kv">'
        f"<div><span>P/E ratio</span><b>{f'{pe:.1f}' if isinstance(pe, (int, float)) else '—'}</b></div>"
        f"<div><span>Market cap</span><b>{compact_money(t.get('market_cap'))}</b></div>"
        "</div>"
        f"{range_html}</div>"
    )


def index_card(i: dict) -> str:
    day, month = i.get("day_change_pct"), i.get("month_change_pct")
    return (
        '<div class="acard">'
        f'<div class="stock-head"><span class="stock-name">{esc(i.get("index"))}</span>'
        '<span class="stock-ticker">INDEX</span></div>'
        f'<div class="stock-price">{i.get("current_value", 0):,.2f}</div>'
        f'<span class="chg {direction_class(day)}">{arrow(day)} {pct(day)} today</span>'
        f' · <span class="chg {direction_class(month)}">{pct(month)} this month</span>'
        "</div>"
    )


def amber_card(title: str, body: str, icon: str = "🛡️") -> str:
    return f'<div class="acard acard-amber"><h4>{icon} {esc(title)}</h4><p>{esc(body)}</p></div>'


def coming_soon_card(title: str, body: str) -> str:
    return (f'<div class="acard acard-soon"><span class="soon-tag">COMING SOON</span>'
            f"<h4>{esc(title)}</h4><p>{esc(body)}</p></div>")


def info_card(title: str, body: str, icon: str = "👋") -> str:
    return f'<div class="acard"><h4>{icon} {esc(title)}</h4><p>{esc(body)}</p></div>'


def big_number_card(label: str, value: str, subtitle: str, chips: list[str]) -> str:
    chip_html = "".join(f'<span class="chip">{esc(c)}</span>' for c in chips)
    return (
        '<div class="acard">'
        f'<div class="section-label" style="margin-top:0">{esc(label)}</div>'
        f'<div class="big-number">{esc(value)}</div>'
        f'<p style="margin-top:4px">{esc(subtitle)}</p>'
        f'<div class="chips-row">{chip_html}</div></div>'
    )


def kv_list(data: dict) -> str:
    items = "".join(
        f"<div><span>{esc(str(k).replace('_', ' '))}</span><b>{esc(v)}</b></div>"
        for k, v in data.items()
        if not isinstance(v, (dict, list)) and v not in (None, "")
    )
    return f'<div class="acard"><div class="kv">{items}</div></div>' if items else ""


def meta_line(text: str) -> str:
    return f'<div class="meta">{esc(text)}</div>'


def disclaimer(text: str) -> str:
    return f'<div class="disclaimer">{esc(text)}</div>' if text else ""
