"""
Financial AI Agent — Streamlit app.

Calls the pipeline directly (no FastAPI server needed). This file only lays
out the page; the pieces live in src/ui/:
    styles.py      all CSS
    components.py  small HTML building blocks
    portfolio.py   "Your Portfolio" card (holdings editor, CSV import)
    analysis.py    "Portfolio Analysis" card (stat cards, tabs, charts)
    chat.py        "AI Portfolio Advisor" chat card
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load env FIRST before any src imports
load_dotenv(Path(__file__).parent / ".env")

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from src import llm
from src.agents import portfolio_health
from src.ui import analysis as analysis_ui
from src.ui import chat, portfolio, styles
from src.ui import components as ui

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Financial AI Agent",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
styles.inject_css()


def model_label() -> str:
    """The model that answered most recently, else the one that will be tried first."""
    models = st.session_state.get("last_models")
    return ", ".join(llm.format_label(p, m) for p, m in models) if models else llm.primary_model_label()


def run_analysis(user: dict) -> None:
    llm.reset_usage()
    with st.spinner("Analyzing your portfolio…"):
        try:
            response = portfolio_health.run(user)
        except Exception:
            logger.exception("Portfolio analysis failed")
            ui.render(ui.banner("We couldn't analyze your portfolio just now. Please try again.",
                                icon="🔧"))
            return
    st.session_state.analysis = {"response": response, "signature": analysis_ui.signature(user)}
    if llm.used_models():
        st.session_state.last_models = llm.used_models()


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
hero_slot = st.empty()  # filled last, so it shows the model that just answered

with st.container(key="card_how"):
    with st.expander("💡 How it works"):
        ui.render(ui.how_it_works())

left, right = st.columns([0.65, 0.35], gap="large")

with left:
    with st.container(key="card_portfolio"):
        user = portfolio.render_card()
        analyze = st.button("✨ Analyze my portfolio", type="primary", key="analyze_btn", width="stretch")
    st.write("")
    analysis_card = st.container(key="card_analysis")

with right:
    with st.container(key="card_chat"):
        chat.render_card(user)

with analysis_card:
    if analyze:
        run_analysis(user)
    analysis_ui.render(st.session_state.get("analysis"), analysis_ui.signature(user))

with hero_slot:
    ui.render(ui.hero(model_label()))
