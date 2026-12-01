"""
"Your Portfolio" card: sample investors, editable holdings (with a live
current-price column), risk profile / benchmark, and CSV import.
Returns the `user` dict the backend agents expect.
"""

from __future__ import annotations

import io
import logging
from datetime import date

import pandas as pd
import streamlit as st

from src.ui import components as ui

logger = logging.getLogger(__name__)

DEFAULT_DATE = date(2023, 1, 1)
CURRENCIES = ["USD", "GBP", "EUR", "JPY", "SGD"]
RISK_PROFILES = ["aggressive", "moderate", "conservative"]
BENCHMARKS = ["S&P 500", "FTSE 100", "NIKKEI 225", "MSCI World"]
MAX_CSV_ROWS = 50

SAMPLE_INVESTORS: dict[str, dict] = {
    "Marcus · heavily invested in Nvidia": {
        "name": "Marcus Webb", "risk": "moderate", "benchmark": "S&P 500",
        "positions": [
            {"ticker": "NVDA", "quantity": 180, "avg_cost": 218.40, "currency": "USD", "purchased_at": "2023-04-12"},
            {"ticker": "AAPL", "quantity": 8, "avg_cost": 168.20, "currency": "USD", "purchased_at": "2024-05-20"},
        ],
    },
    "Alex · active tech trader": {
        "name": "Alex Chen", "risk": "aggressive", "benchmark": "S&P 500",
        "positions": [
            {"ticker": "AAPL", "quantity": 60, "avg_cost": 142.30, "currency": "USD", "purchased_at": "2023-08-04"},
            {"ticker": "MSFT", "quantity": 40, "avg_cost": 305.10, "currency": "USD", "purchased_at": "2023-09-01"},
            {"ticker": "NVDA", "quantity": 35, "avg_cost": 412.85, "currency": "USD", "purchased_at": "2023-11-15"},
            {"ticker": "GOOGL", "quantity": 25, "avg_cost": 132.40, "currency": "USD", "purchased_at": "2023-10-22"},
        ],
    },
    "Robert · retiree, dividend stocks": {
        "name": "Robert Chen", "risk": "conservative", "benchmark": "S&P 500",
        "positions": [
            {"ticker": "JNJ", "quantity": 100, "avg_cost": 155.0, "currency": "USD", "purchased_at": "2020-01-15"},
            {"ticker": "PG", "quantity": 80, "avg_cost": 135.0, "currency": "USD", "purchased_at": "2020-03-10"},
        ],
    },
    "Jamie · brand-new investor (no holdings)": {
        "name": "Jamie Patel", "risk": "moderate", "benchmark": "S&P 500", "positions": [],
    },
}
DEFAULT_INVESTOR = "Marcus · heavily invested in Nvidia"

CSV_TEMPLATE = (
    "ticker,quantity,avg_cost,purchased_at,currency\n"
    "AAPL,10,150.00,2023-01-15,USD\n"
    "MSFT,5,300.00,2023-06-01,USD\n"
)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def _row(ticker="", quantity=None, avg_cost=None, purchased_at=None, currency="USD") -> dict:
    if isinstance(purchased_at, str):
        try:
            purchased_at = date.fromisoformat(purchased_at[:10])
        except ValueError:
            purchased_at = DEFAULT_DATE
    return {
        "ticker": (str(ticker).strip().upper() if ticker and not pd.isna(ticker) else ""),
        "quantity": None if quantity is None or pd.isna(quantity) else float(quantity),
        "avg_cost": None if avg_cost is None or pd.isna(avg_cost) else float(avg_cost),
        "purchased_at": purchased_at if isinstance(purchased_at, date) else DEFAULT_DATE,
        "currency": currency if currency in CURRENCIES else "USD",
    }


def load_investor(label: str) -> None:
    profile = SAMPLE_INVESTORS[label]
    st.session_state.holdings = [_row(**p) for p in profile["positions"]]
    st.session_state.investor_name = profile["name"]
    st.session_state.risk_profile = profile["risk"]
    st.session_state.benchmark = profile["benchmark"]
    st.session_state.editor_version = st.session_state.get("editor_version", 0) + 1
    st.session_state.csv_notice = None
    st.session_state.analysis = None


def init_state() -> None:
    if "holdings" not in st.session_state:
        st.session_state.sample_choice = DEFAULT_INVESTOR
        load_investor(DEFAULT_INVESTOR)


def _on_sample_change() -> None:
    load_investor(st.session_state.sample_choice)


# ---------------------------------------------------------------------------
# Live prices
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300, show_spinner=False)
def _fetch_price(ticker: str) -> float | None:
    try:
        import yfinance as yf
        hist = yf.Ticker(ticker).history(period="5d")
        if hist.empty:
            return None
        return round(float(hist["Close"].iloc[-1]), 2)
    except Exception as exc:  # rate-limited / blocked / unknown ticker
        logger.warning("Price lookup failed for %s: %s", ticker, exc)
        return None


def fetch_prices(tickers: list[str]) -> dict[str, float | None]:
    return {t: _fetch_price(t) for t in tickers if t}


# ---------------------------------------------------------------------------
# CSV import
# ---------------------------------------------------------------------------

_ALIASES = {
    "symbol": "ticker", "shares": "quantity", "qty": "quantity",
    "avg_price": "avg_cost", "average_cost": "avg_cost", "cost": "avg_cost", "price": "avg_cost",
    "buy_date": "purchased_at", "date": "purchased_at", "purchase_date": "purchased_at",
}


def parse_csv(raw: bytes) -> tuple[list[dict], str | None, int]:
    """Returns (rows, error_message, skipped_count)."""
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception:
        return [], "We couldn't read that file. Please upload a .csv like the template.", 0
    df.columns = [_ALIASES.get(c.strip().lower(), c.strip().lower()) for c in df.columns]
    missing = [c for c in ("ticker", "quantity", "avg_cost") if c not in df.columns]
    if missing:
        return [], f"The file is missing these columns: {', '.join(missing)}.", 0

    rows, skipped = [], 0
    for rec in df.head(MAX_CSV_ROWS).to_dict("records"):
        try:
            row = _row(
                ticker=rec.get("ticker"),
                quantity=pd.to_numeric(rec.get("quantity"), errors="coerce"),
                avg_cost=pd.to_numeric(rec.get("avg_cost"), errors="coerce"),
                purchased_at=str(rec.get("purchased_at") or "")[:10] or None,
                currency=str(rec.get("currency") or "USD").strip().upper(),
            )
        except Exception:
            skipped += 1
            continue
        if row["ticker"] and (row["quantity"] or 0) > 0 and (row["avg_cost"] or 0) > 0:
            rows.append(row)
        else:
            skipped += 1
    skipped += max(0, len(df) - MAX_CSV_ROWS)
    if not rows:
        return [], "No valid holdings found. Each row needs a ticker, a quantity and an average cost above zero.", skipped
    return rows, None, skipped


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

def _editor_rows(df: pd.DataFrame) -> list[dict]:
    rows = []
    for rec in df.to_dict("records"):
        if not any(v not in (None, "") and not (isinstance(v, float) and pd.isna(v))
                   for k, v in rec.items() if k != "current_price"):
            continue  # fully blank row
        pa = rec.get("purchased_at")
        if isinstance(pa, pd.Timestamp):
            pa = pa.date()
        elif pa is None or (isinstance(pa, float) and pd.isna(pa)) or pa is pd.NaT:
            pa = DEFAULT_DATE
        rows.append(_row(rec.get("ticker"), rec.get("quantity"), rec.get("avg_cost"), pa,
                         rec.get("currency") or "USD"))
    return rows


def to_positions(rows: list[dict]) -> list[dict]:
    """Only complete, valid rows go to the backend (avg_cost > 0 avoids divide-by-zero)."""
    return [
        {
            "ticker": r["ticker"], "quantity": r["quantity"], "avg_cost": r["avg_cost"],
            "currency": r["currency"], "purchased_at": r["purchased_at"].isoformat(),
        }
        for r in rows
        if r["ticker"] and (r["quantity"] or 0) > 0 and (r["avg_cost"] or 0) > 0
    ]


# ---------------------------------------------------------------------------
# Card
# ---------------------------------------------------------------------------

def render_card() -> dict:
    """Render the portfolio card body and return the backend `user` dict."""
    init_state()
    ui.render(ui.card_title("Your Portfolio",
                            "Pick a sample investor or edit the holdings below. Changes apply instantly."))

    st.selectbox("Load sample investor", list(SAMPLE_INVESTORS), key="sample_choice",
                 on_change=_on_sample_change)

    # --- Holdings editor (with live current price) -------------------------
    rows: list[dict] = st.session_state.holdings
    prices = fetch_prices([r["ticker"] for r in rows])
    table = pd.DataFrame(rows, columns=["ticker", "quantity", "avg_cost", "purchased_at", "currency"])
    table["current_price"] = [prices.get(r["ticker"]) for r in rows]

    ui.render(ui.section_label("Holdings"))
    edited = st.data_editor(
        table,
        key=f"holdings_editor_{st.session_state.editor_version}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        disabled=["current_price"],
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", help="Stock symbol, e.g. AAPL", max_chars=12),
            "quantity": st.column_config.NumberColumn("Shares", min_value=0, format="localized"),
            "avg_cost": st.column_config.NumberColumn("Avg buy price", min_value=0, format="dollar",
                                                      help="What you paid per share, on average"),
            "purchased_at": st.column_config.DateColumn("Buy date", format="YYYY-MM-DD"),
            "currency": st.column_config.SelectboxColumn("Currency", options=CURRENCIES, default="USD"),
            "current_price": st.column_config.NumberColumn("Current price", format="dollar",
                                                           help="Live price (refreshed every 5 minutes)"),
        },
    )
    new_rows = _editor_rows(edited)
    if new_rows != rows:
        # Store the edit as the new baseline and remount the editor so prices refresh.
        st.session_state.holdings = new_rows
        st.session_state.editor_version += 1
        st.rerun()

    priced = [t for t, p in prices.items() if p is not None]
    if rows and not priced:
        ui.render(ui.banner("Live prices are unavailable right now. The analysis will use your average "
                            "buy price until market data comes back."))
    elif len(priced) < len(prices):
        missing = ", ".join(t for t, p in prices.items() if p is None)
        ui.render(ui.banner(f"We couldn't find a live price for {missing}. Check the ticker symbol."))

    # --- Profile -------------------------------------------------------------
    c1, c2 = st.columns(2)
    c1.selectbox("Risk profile", RISK_PROFILES, key="risk_profile",
                 format_func=str.capitalize, help="How much ups and downs you're comfortable with")
    c2.selectbox("Compare against", BENCHMARKS, key="benchmark",
                 help="The market index your returns are compared with")

    # --- CSV import ------------------------------------------------------------
    with st.expander("📄 Import holdings from a CSV file"):
        st.caption("Columns: ticker, quantity, avg_cost, purchased_at (YYYY-MM-DD), currency.")
        st.download_button("Download a template", CSV_TEMPLATE, file_name="portfolio_template.csv",
                           mime="text/csv")
        upload = st.file_uploader("Upload CSV", type=["csv"], key="csv_upload", label_visibility="collapsed")
        if upload is not None and upload.file_id != st.session_state.get("csv_file_id"):
            st.session_state.csv_file_id = upload.file_id
            parsed, error, skipped = parse_csv(upload.getvalue())
            if error:
                st.session_state.csv_notice = ("amber", error)
            else:
                st.session_state.holdings = parsed
                st.session_state.editor_version += 1
                st.session_state.analysis = None
                note = f"Loaded {len(parsed)} holdings from {upload.name}."
                if skipped:
                    note += f" Skipped {skipped} incomplete row{'s' if skipped != 1 else ''}."
                st.session_state.csv_notice = ("green", note)
                st.rerun()

    notice = st.session_state.get("csv_notice")
    if notice:
        kind, text = notice
        ui.render(ui.banner(text, kind=kind, icon="✅" if kind == "green" else "⚠️"))

    return {
        "user_id": "usr_streamlit",
        "name": st.session_state.investor_name,
        "risk_profile": st.session_state.risk_profile,
        "positions": to_positions(st.session_state.holdings),
        "preferences": {"preferred_benchmark": st.session_state.benchmark},
    }
