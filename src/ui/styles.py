"""
All custom CSS for the Streamlit app, in one place.

White "cards" are real Streamlit containers created with
st.container(key="card_<name>"); Streamlit adds the class `st-key-card_<name>`,
which the rules below style. That lets native widgets live inside the cards.
"""

import streamlit as st

CSS = """
<style>
:root {
  --ink: #1E2235;
  --muted: #6B7280;
  --soft: #9CA3AF;
  --line: #ECEAF6;
  --brand-1: #6E8EF5;
  --brand-2: #7B5CD6;
  --up: #16A34A;
  --down: #DC2626;
}

html, body, .stApp, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}

/* ---------- Page ---------- */
.stApp {
  background: linear-gradient(135deg, #6E8EF5 0%, #7B5CD6 100%) fixed;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent; }
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1320px;
  padding-top: 2rem;
  padding-bottom: 3rem;
}

/* Hide Streamlit chrome: menu, footer, toolbar, Deploy button, header bar */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stAppDeployButton"], [data-testid="stStatusWidget"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none; }

/* ---------- Cards ---------- */
div[class*="st-key-card_"] {
  background: #FFFFFF;
  border-radius: 18px;
  box-shadow: 0 14px 40px rgba(37, 24, 99, 0.18);
  padding: 24px 26px 26px;
}
.card-title { font-size: 1.2rem; font-weight: 700; color: var(--ink); margin: 0; }
.card-sub { color: var(--muted); font-size: 0.9rem; margin: 2px 0 4px; }
.section-label { font-size: 0.8rem; font-weight: 600; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.06em; margin: 8px 0 2px; }

/* ---------- Hero ---------- */
.hero { color: #FFFFFF; padding: 4px 2px 18px; }
.hero h1 { font-size: 2.7rem; font-weight: 800; letter-spacing: -0.02em; margin: 0;
  color: #FFFFFF; line-height: 1.1; }
.hero p { font-size: 1.12rem; opacity: 0.92; margin: 8px 0 16px; }
.pill { display: inline-flex; align-items: center; gap: 6px;
  background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.4);
  color: #FFFFFF; padding: 6px 14px; border-radius: 999px; font-weight: 600;
  font-size: 0.85rem; backdrop-filter: blur(6px); }
@media (max-width: 640px) { .hero h1 { font-size: 2rem; } }

/* "How it works" card is slimmer */
div.st-key-card_how { padding: 6px 14px; margin-bottom: 6px; }
div.st-key-card_how [data-testid="stExpander"] details { border: 0; }
.steps { display: flex; gap: 10px; flex-wrap: wrap; align-items: stretch; margin: 4px 0 6px; }
.step { flex: 1 1 160px; background: #F7F6FD; border-radius: 14px; padding: 14px 14px 12px; }
.step .num { display: inline-flex; width: 26px; height: 26px; border-radius: 50%;
  align-items: center; justify-content: center; color: #fff; font-weight: 700; font-size: 0.8rem;
  background: linear-gradient(135deg, var(--brand-1), var(--brand-2)); }
.step .t { font-weight: 700; color: var(--ink); margin: 8px 0 2px; }
.step .d { color: var(--muted); font-size: 0.86rem; line-height: 1.4; }

/* ---------- Stat cards ---------- */
.stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin: 10px 0 14px; }
@media (max-width: 760px) { .stats { grid-template-columns: 1fr; } }
.stat { border-radius: 16px; padding: 18px 18px 16px; color: #FFFFFF;
  box-shadow: 0 10px 24px rgba(30, 20, 80, 0.16); min-height: 112px; }
.stat .label { font-size: 0.76rem; font-weight: 600; text-transform: uppercase;
  letter-spacing: 0.07em; opacity: 0.92; }
.stat .value { font-size: 1.95rem; font-weight: 800; margin-top: 6px; line-height: 1.1; }
.stat .delta { display: inline-block; margin-top: 10px; background: rgba(255,255,255,0.96);
  color: var(--ink); border-radius: 999px; padding: 3px 10px; font-size: 0.78rem; font-weight: 700;
  white-space: nowrap; }
.stat .tip { cursor: help; opacity: 0.9; font-size: 0.95rem; margin-left: 4px; }
.g-cyan { background: linear-gradient(135deg, #22D3EE 0%, #3B82F6 100%); }
.g-indigo { background: linear-gradient(135deg, #6366F1 0%, #A855F7 100%); }
.g-pink { background: linear-gradient(135deg, #EC4899 0%, #FF7F6B 100%); }
.up { color: var(--up); }
.down { color: var(--down); }

/* ---------- Risk badge ---------- */
.risk { display: flex; align-items: center; gap: 12px; background: #FAFAFE;
  border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; margin: 0 0 8px; }
.risk .txt { color: var(--ink); font-size: 0.95rem; }
.badge { border-radius: 999px; padding: 4px 12px; font-weight: 700; font-size: 0.78rem; white-space: nowrap; }
.badge-low { background: #DCFCE7; color: #166534; }
.badge-medium { background: #FEF3C7; color: #92400E; }
.badge-high { background: #FEE2E2; color: #991B1B; }
.badge-none { background: #F3F4F6; color: #4B5563; }

/* ---------- Banners ---------- */
.banner { border-radius: 12px; padding: 10px 14px; font-size: 0.9rem; margin: 6px 0; line-height: 1.45; }
.banner-amber { background: #FFF7E6; border: 1px solid #F6D08B; color: #7A4E00; }
.banner-green { background: #ECFDF3; border: 1px solid #A7E3BF; color: #14532D; }
.banner-blue { background: #EEF2FF; border: 1px solid #C7D2FE; color: #3730A3; }

/* ---------- Answer cards (chat) ---------- */
.acard { border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px;
  background: #FFFFFF; margin: 4px 0 8px; }
.acard h4 { margin: 0 0 4px; font-size: 1rem; color: var(--ink); }
.acard p { margin: 0; color: #374151; font-size: 0.92rem; line-height: 1.5; }
.acard-amber { background: #FFFBF2; border-color: #F6D08B; }
.acard-amber h4 { color: #7A4E00; }
.acard-soon { background: #F7F6FD; border-color: #E2DCFA; }
.soon-tag { display: inline-block; background: linear-gradient(135deg, var(--brand-1), var(--brand-2));
  color: #fff; font-size: 0.7rem; font-weight: 700; padding: 2px 9px; border-radius: 999px;
  margin-bottom: 6px; letter-spacing: 0.04em; }
.stock-head { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.stock-name { font-weight: 700; color: var(--ink); }
.stock-ticker { color: var(--soft); font-size: 0.82rem; font-weight: 600; }
.stock-price { font-size: 1.7rem; font-weight: 800; color: var(--ink); margin: 2px 0; }
.chg { font-weight: 700; font-size: 0.9rem; }
.kv { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 14px; margin-top: 10px; }
.kv div span { display: block; color: var(--soft); font-size: 0.74rem; font-weight: 600;
  text-transform: uppercase; letter-spacing: 0.05em; }
.kv div b { color: var(--ink); font-size: 0.95rem; }
.range { margin-top: 12px; }
.range .bar { position: relative; height: 6px; border-radius: 6px;
  background: linear-gradient(90deg, #FCA5A5, #FDE68A, #86EFAC); }
.range .dot { position: absolute; top: -4px; width: 14px; height: 14px; border-radius: 50%;
  background: #FFFFFF; border: 3px solid var(--brand-2); transform: translateX(-50%); }
.range .ends { display: flex; justify-content: space-between; color: var(--soft); font-size: 0.75rem; margin-top: 6px; }
.big-number { font-size: 2.2rem; font-weight: 800; line-height: 1.1;
  background: linear-gradient(135deg, var(--brand-1), var(--brand-2));
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.chips-row { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.chip { background: #F3F1FD; color: #4C3DB0; border-radius: 999px; padding: 3px 10px; font-size: 0.8rem; font-weight: 600; }
.meta { color: var(--soft); font-size: 0.76rem; margin-top: 2px; }
.disclaimer { color: var(--soft); font-size: 0.74rem; font-style: italic; margin-top: 6px; line-height: 1.4; }

/* ---------- Insights ---------- */
.insight { display: flex; gap: 12px; align-items: flex-start; border: 1px solid var(--line);
  border-radius: 14px; padding: 12px 14px; margin: 8px 0; background: #FFFFFF; }
.insight .ic { font-size: 1.3rem; line-height: 1; }
.insight p { margin: 0; color: #374151; font-size: 0.93rem; line-height: 1.5; }
.insight-warning { background: #FFFBF2; border-color: #F6D08B; }

/* ---------- Summary table ---------- */
.sumtable { width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 0.93rem; }
.sumtable td { padding: 9px 4px; border-bottom: 1px solid var(--line); color: #374151; }
.sumtable td:last-child { text-align: right; font-weight: 700; color: var(--ink); }

/* ---------- Placeholder ---------- */
.empty { text-align: center; padding: 26px 10px; color: var(--muted); }
.empty .big { font-size: 2rem; }

/* ---------- Buttons & inputs ---------- */
button[data-testid="stBaseButton-primary"], button[kind="primary"] {
  background: linear-gradient(135deg, #6E8EF5 0%, #7B5CD6 100%) !important;
  border: 0 !important; color: #FFFFFF !important; border-radius: 12px !important;
  font-weight: 700 !important; box-shadow: 0 8px 22px rgba(110, 92, 214, 0.35);
  transition: transform 0.1s ease, box-shadow 0.2s ease;
}
button[data-testid="stBaseButton-primary"]:hover { transform: translateY(-1px);
  box-shadow: 0 12px 26px rgba(110, 92, 214, 0.45); }
div.st-key-analyze_btn button { min-height: 3.1rem; font-size: 1.05rem !important; }
div.st-key-chips button {
  border-radius: 999px !important; border: 1px solid #DDD8F5 !important;
  background: #F6F4FF !important; color: #4C3DB0 !important; font-size: 0.84rem !important;
  font-weight: 600 !important; min-height: 2.2rem; padding: 0.2rem 0.7rem !important;
}
div.st-key-chips button:hover { background: #ECE8FF !important; border-color: #C9C0F5 !important; }
div.st-key-chips button p, div.st-key-chips button div {
  white-space: normal !important; overflow: visible !important; text-overflow: clip !important;
  line-height: 1.25; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] { border-radius: 10px !important; }
[data-testid="stChatInput"] > div { border-radius: 14px !important; }
[data-testid="stFileUploaderDropzone"] { border-radius: 12px; }
[data-testid="stExpander"] details { border-radius: 14px; border-color: var(--line); }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border-radius: 12px; overflow: hidden; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { font-weight: 600; padding: 8px 12px; }

/* Chat */
div.st-key-chat_history { border: 1px solid var(--line); border-radius: 14px; background: #FCFCFF; }
[data-testid="stChatMessage"] { background: transparent; padding: 0.5rem 0.25rem; gap: 0.6rem; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li { font-size: 0.92rem; line-height: 1.55; }
[data-testid="stChatMessageAvatarCustom"], [data-testid="stChatMessage"] > div:first-child img {
  width: 1.8rem; height: 1.8rem; font-size: 1rem; }
</style>
"""


def inject_css() -> None:
    """Add the app's CSS once per run (a style-only st.html takes no space)."""
    st.html(CSS)
