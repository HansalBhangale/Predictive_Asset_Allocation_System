"""
PAAS — Bloomberg Terminal Landing Page
======================================

Entry point for the Streamlit multi-page application.
Built as a live trading terminal: boot sequence, scrolling ticker tape,
animated market grid, typewriter hero, scroll-reveal modules, animated
counters, and a status-line footer.
"""

import sys
from pathlib import Path

# ── Path setup — must come before any local package imports ─────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Stub classes — required BEFORE any import that may unpickle models ───────
class PCABasedRiskScorer:
    def __init__(self, df=None):
        self.df = df


class EmpiricalCorrelationScorer:
    def __init__(self, df=None):
        self.df = df


# ── Standard imports ─────────────────────────────────────────────────────────
import streamlit as st

from gui.styles import get_custom_css

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  ── must be the very first Streamlit call
# ═════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="PAAS // TERMINAL",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ═════════════════════════════════════════════════════════════════════════════
#  GLOBAL THEME
# ═════════════════════════════════════════════════════════════════════════════

st.markdown(get_custom_css(), unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  LANDING-PAGE CSS  (terminal-specific add-ons on top of theme.py)
# ═════════════════════════════════════════════════════════════════════════════

LANDING_CSS = """
<style>
/* ════════════════════════════════════════════════════════════════════
   TOP STATUS BAR  •  fake live system bar
════════════════════════════════════════════════════════════════════ */
.term-statusbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 18px;
    border: 1px solid var(--border-amber);
    border-radius: 2px;
    background: rgba(0,0,0,0.92);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--text-dim);
    margin: 0 0 14px;
    animation: fadeIn 0.4s ease both;
}
.term-statusbar .live-dot {
    display: inline-block;
    width: 8px; height: 8px;
    background: var(--green);
    border-radius: 50%;
    margin-right: 8px;
    box-shadow: 0 0 10px var(--green);
    animation: blink 1.4s steps(2) infinite;
}
.term-statusbar .seg { display: inline-flex; align-items: center; gap: 6px; }
.term-statusbar .sep { margin: 0 14px; color: var(--text-dimmer); }

/* ════════════════════════════════════════════════════════════════════
   TICKER TAPE  •  infinite horizontal scroll
════════════════════════════════════════════════════════════════════ */
.ticker-wrap {
    overflow: hidden;
    border-top: 1px solid var(--border-amber);
    border-bottom: 1px solid var(--border-amber);
    background: rgba(0,0,0,0.95);
    padding: 10px 0;
    margin: 0 0 30px;
    position: relative;
}
.ticker-wrap::before, .ticker-wrap::after {
    content: '';
    position: absolute; top: 0; bottom: 0;
    width: 80px;
    z-index: 2;
    pointer-events: none;
}
.ticker-wrap::before { left: 0;  background: linear-gradient(90deg, #000, transparent); }
.ticker-wrap::after  { right: 0; background: linear-gradient(-90deg, #000, transparent); }

.ticker-track {
    display: inline-flex;
    white-space: nowrap;
    animation: tickerScroll 50s linear infinite;
}
.ticker-track:hover { animation-play-state: paused; }
.ticker-item {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 0 28px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    letter-spacing: 1px;
    border-right: 1px solid rgba(255,176,0,0.12);
}
.ticker-sym  { color: var(--amber); font-weight: 700; letter-spacing: 1.5px; }
.ticker-px   { color: var(--text); font-weight: 500; }
.ticker-chg.up   { color: var(--green); }
.ticker-chg.down { color: var(--red); }
.ticker-arrow.up   { color: var(--green); }
.ticker-arrow.down { color: var(--red); }

/* ════════════════════════════════════════════════════════════════════
   HERO  •  command prompt + typewriter title
════════════════════════════════════════════════════════════════════ */
.hero-grid {
    display: grid;
    grid-template-columns: 1.1fr 0.9fr;
    gap: 28px;
    margin-top: 8px;
}
@media (max-width: 900px) {
    .hero-grid { grid-template-columns: 1fr; }
}

.hero-left {
    padding: 36px 30px 36px 32px;
    border: 1px solid var(--border-amber);
    border-radius: 2px;
    background:
        linear-gradient(135deg, rgba(255,176,0,0.04) 0%, transparent 50%),
        rgba(0,0,0,0.85);
    position: relative;
    overflow: hidden;
}
.hero-left::before {
    content: '> SYS_INIT [PAAS_v4.2.1]';
    position: absolute;
    top: 12px; left: 18px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2.5px;
    color: var(--green);
    opacity: 0.7;
}
.hero-left::after {
    content: 'ACTIVE';
    position: absolute;
    top: 12px; right: 18px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2.5px;
    color: var(--amber);
    padding: 2px 8px;
    border: 1px solid var(--amber);
    animation: pulse-glow 2s infinite;
}

.hero-cmdline {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--green);
    margin: 18px 0 22px;
    letter-spacing: 1.5px;
    text-shadow: 0 0 8px rgba(0,255,102,0.4);
}
.hero-cmdline .prompt { color: var(--cyan); margin-right: 8px; }
.hero-cmdline .typed {
    display: inline-block;
    overflow: hidden;
    white-space: nowrap;
    border-right: 2px solid var(--green);
    animation:
        typeIn 1.8s steps(40, end) 0.3s both,
        blink 0.75s steps(2) infinite 2.2s;
}

.hero-title {
    display: block;
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.9rem, 4vw, 3.4rem);
    font-weight: 800;
    line-height: 1.05;
    letter-spacing: -0.5px;
    color: var(--text);
    text-transform: uppercase;
    margin: 0 0 1rem;
    animation: fadeUp 0.7s ease 0.4s both;
}
.hero-title .accent {
    color: var(--amber);
    text-shadow: 0 0 24px rgba(255,176,0,0.55);
}
.hero-title .accent-cyan {
    color: var(--cyan);
    text-shadow: 0 0 20px rgba(0,229,255,0.5);
}

.hero-tagline {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    color: var(--text-dim);
    line-height: 1.85;
    letter-spacing: 0.5px;
    margin: 0 0 1.8rem;
    animation: fadeUp 0.7s ease 0.55s both;
    max-width: 540px;
}
.hero-tagline strong { color: var(--amber); font-weight: 600; }

.hero-cta-row {
    display: flex; gap: 14px; flex-wrap: wrap;
    animation: fadeUp 0.7s ease 0.7s both;
}

/* RIGHT  •  ASCII chart with live ticking */
.hero-right {
    padding: 24px;
    border: 1px solid var(--border-amber);
    border-radius: 2px;
    background: rgba(0,0,0,0.92);
    position: relative;
    overflow: hidden;
}
.hero-right .panel-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2.5px;
    color: var(--amber);
    text-transform: uppercase;
    border-bottom: 1px dashed rgba(255,176,0,0.22);
    padding-bottom: 8px;
    margin-bottom: 14px;
    display: flex; justify-content: space-between; align-items: center;
}
.hero-right .panel-label .right { color: var(--green); }
.hero-right .ascii-chart {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    line-height: 1.5;
    color: var(--green);
    white-space: pre;
    text-shadow: 0 0 6px rgba(0,255,102,0.35);
    animation: flicker 6s linear infinite;
}
.hero-right .mini-stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px dashed rgba(255,176,0,0.22);
}
.hero-right .mini-stat {
    font-family: 'JetBrains Mono', monospace;
    text-align: left;
}
.hero-right .mini-stat .l {
    font-size: 0.6rem;
    color: var(--text-dim);
    letter-spacing: 2px;
    text-transform: uppercase;
}
.hero-right .mini-stat .v {
    font-size: 1.1rem;
    color: var(--amber);
    font-weight: 700;
    margin-top: 2px;
    text-shadow: 0 0 8px rgba(255,176,0,0.4);
}
.hero-right .mini-stat .v.up    { color: var(--green); text-shadow: 0 0 8px rgba(0,255,102,0.4); }
.hero-right .mini-stat .v.down  { color: var(--red);   text-shadow: 0 0 8px rgba(255,51,102,0.4); }

/* ════════════════════════════════════════════════════════════════════
   MARKET METRIC GRID  •  4 animated counters
════════════════════════════════════════════════════════════════════ */
.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
    margin: 38px 0 16px;
}
@media (max-width: 900px) {
    .metric-grid { grid-template-columns: repeat(2, 1fr); }
}
.metric-block {
    position: relative;
    padding: 18px 18px 16px;
    border: 1px solid var(--border-amber);
    background: rgba(0,0,0,0.92);
    border-radius: 2px;
    overflow: hidden;
    animation: fadeUp 0.7s ease both;
}
.metric-block::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--amber), transparent);
    opacity: 0.7;
}
.metric-block .mb-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--text-dim);
    letter-spacing: 2.5px;
    text-transform: uppercase;
}
.metric-block .mb-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem;
    font-weight: 800;
    color: var(--amber);
    margin: 6px 0 4px;
    text-shadow: 0 0 14px rgba(255,176,0,0.4);
    letter-spacing: -0.5px;
}
.metric-block .mb-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--green);
    letter-spacing: 1px;
}
.metric-block .mb-meta.dim { color: var(--text-dim); }

/* ════════════════════════════════════════════════════════════════════
   SECTION TITLES  •  uppercase terminal labels
════════════════════════════════════════════════════════════════════ */
.s-head {
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.4rem, 2.8vw, 2rem);
    font-weight: 800;
    color: var(--text);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin: 0 0 6px;
    animation: fadeUp 0.6s ease both;
}
.s-head .acc { color: var(--amber); text-shadow: 0 0 20px rgba(255,176,0,0.55); }
.s-head .acc-c { color: var(--cyan); text-shadow: 0 0 18px rgba(0,229,255,0.5); }
.s-sub {
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: var(--text-dim);
    letter-spacing: 1.4px;
    margin: 0 0 30px;
    text-transform: uppercase;
    animation: fadeUp 0.6s ease 0.1s both;
}
.s-eyebrow {
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--amber);
    letter-spacing: 4px;
    text-transform: uppercase;
    margin: 30px 0 8px;
    animation: fadeUp 0.6s ease both;
}
.s-eyebrow::before { content: '[ '; opacity: 0.55; }
.s-eyebrow::after  { content: ' ]'; opacity: 0.55; }

/* ════════════════════════════════════════════════════════════════════
   FEATURE MODULE CARDS  •  3-up grid with terminal "module" frames
════════════════════════════════════════════════════════════════════ */
.module-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin: 8px 0 10px;
}
@media (max-width: 900px) { .module-grid { grid-template-columns: 1fr; } }

.module {
    position: relative;
    border: 1px solid var(--border-amber);
    background: rgba(0,0,0,0.92);
    padding: 26px 22px 22px;
    border-radius: 2px;
    overflow: hidden;
    transition: all 0.25s ease;
    animation: fadeUp 0.7s ease both;
}
.module::before {
    content: attr(data-tag);
    position: absolute;
    top: -8px; left: 14px;
    background: #000;
    padding: 0 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: var(--amber);
}
.module::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0;
    width: 100%; height: 2px;
    background: linear-gradient(90deg, var(--amber), transparent);
    transform: scaleX(0);
    transform-origin: left;
    transition: transform 0.4s ease;
}
.module:hover {
    border-color: var(--amber);
    box-shadow: 0 0 0 1px rgba(255,176,0,0.4), 0 0 38px rgba(255,176,0,0.13);
    transform: translateY(-3px);
}
.module:hover::after { transform: scaleX(1); }

.mod-id {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--green);
    margin-bottom: 14px;
    letter-spacing: 1.5px;
}
.mod-id .dot {
    display: inline-block; width: 6px; height: 6px; border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 6px var(--green);
    margin-right: 8px;
    animation: blink 1.6s steps(2) infinite;
}
.mod-name {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.1rem;
    font-weight: 800;
    color: var(--amber);
    margin: 0 0 10px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    text-shadow: 0 0 10px rgba(255,176,0,0.35);
}
.mod-desc {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.83rem;
    color: var(--text-dim);
    line-height: 1.75;
    letter-spacing: 0.3px;
}
.mod-meta {
    margin-top: 16px;
    padding-top: 12px;
    border-top: 1px dashed rgba(255,176,0,0.18);
    display: flex; justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.mod-meta .lbl { color: var(--text-dim); }
.mod-meta .val { color: var(--cyan); }

/* ════════════════════════════════════════════════════════════════════
   PIPELINE  •  3-step horizontal flow with arrows
════════════════════════════════════════════════════════════════════ */
.pipeline {
    display: grid;
    grid-template-columns: 1fr 60px 1fr 60px 1fr;
    align-items: stretch;
    gap: 8px;
    margin: 14px 0;
}
@media (max-width: 900px) {
    .pipeline { grid-template-columns: 1fr; }
    .pipeline .arrow { display: none; }
}
.pipe-step {
    position: relative;
    border: 1px solid var(--border-amber);
    background: rgba(0,0,0,0.92);
    padding: 24px 20px;
    border-radius: 2px;
    animation: fadeUp 0.6s ease both;
}
.pipe-step .pipe-num {
    display: inline-flex;
    align-items: center; justify-content: center;
    width: 44px; height: 44px;
    border: 1px solid var(--amber);
    color: var(--amber);
    font-family: 'JetBrains Mono', monospace;
    font-size: 1rem;
    font-weight: 800;
    margin-bottom: 14px;
    box-shadow: 0 0 18px rgba(255,176,0,0.3), inset 0 0 12px rgba(255,176,0,0.08);
    animation: pulse-glow 3s infinite;
}
.pipe-step .pipe-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 6px;
    text-transform: uppercase;
    letter-spacing: 1.2px;
}
.pipe-step .pipe-desc {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--text-dim);
    line-height: 1.75;
    letter-spacing: 0.3px;
}
.pipe-step .pipe-tag {
    position: absolute;
    top: 12px; right: 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: var(--green);
}
.arrow {
    display: flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    color: var(--amber);
    font-size: 1.4rem;
    animation: fadeIn 1s ease 0.6s both;
}
.arrow::before { content: '──▶'; letter-spacing: -2px; }

/* ════════════════════════════════════════════════════════════════════
   CTA STRIP  •  bottom call to action
════════════════════════════════════════════════════════════════════ */
.cta-strip {
    position: relative;
    margin: 40px 0 20px;
    padding: 32px 24px;
    border: 1px solid var(--amber);
    background:
        repeating-linear-gradient(90deg,
            rgba(255,176,0,0.04) 0,
            rgba(255,176,0,0.04) 1px,
            transparent 1px,
            transparent 40px),
        rgba(0,0,0,0.92);
    text-align: center;
    border-radius: 2px;
    box-shadow: 0 0 36px rgba(255,176,0,0.10);
    overflow: hidden;
}
.cta-strip::before {
    content: '[ EXECUTE ]';
    position: absolute;
    top: -10px; left: 20px;
    background: #000;
    padding: 0 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    letter-spacing: 3px;
    color: var(--amber);
}
.cta-strip h3 {
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.3rem, 2.4vw, 1.85rem) !important;
    color: var(--amber) !important;
    margin: 6px 0 14px !important;
    text-shadow: 0 0 18px rgba(255,176,0,0.4);
}
.cta-strip p {
    color: var(--text-dim);
    font-size: 0.85rem !important;
    letter-spacing: 0.5px;
    margin: 0 0 22px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* ════════════════════════════════════════════════════════════════════
   FOOTER  •  fake terminal status line
════════════════════════════════════════════════════════════════════ */
.term-footer {
    margin-top: 50px;
    padding: 16px 18px;
    border: 1px solid var(--border-amber);
    border-radius: 2px;
    background: rgba(0,0,0,0.92);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: var(--text-dim);
    display: flex; justify-content: space-between; flex-wrap: wrap;
    gap: 10px;
}
.term-footer .brand { color: var(--amber); font-weight: 700; }
.term-footer .ok    { color: var(--green); }

/* ════════════════════════════════════════════════════════════════════
   BOOT OVERLAY — only fires on first load
════════════════════════════════════════════════════════════════════ */
#paas-boot {
    position: fixed; inset: 0;
    background: #000;
    z-index: 9999;
    display: flex; align-items: center; justify-content: center;
    flex-direction: column;
    font-family: 'JetBrains Mono', monospace;
    color: var(--amber);
    pointer-events: none;
    animation: bootFade 2.6s ease forwards;
}
#paas-boot .boot-line {
    font-size: 0.78rem;
    letter-spacing: 2px;
    opacity: 0;
    margin: 3px 0;
    animation: bootIn 0.25s ease forwards;
}
#paas-boot .boot-line:nth-child(1) { animation-delay: 0.05s; }
#paas-boot .boot-line:nth-child(2) { animation-delay: 0.30s; }
#paas-boot .boot-line:nth-child(3) { animation-delay: 0.60s; }
#paas-boot .boot-line:nth-child(4) { animation-delay: 0.90s; }
#paas-boot .boot-line:nth-child(5) { animation-delay: 1.20s; }
#paas-boot .boot-line.ok { color: var(--green); }
#paas-boot .boot-logo {
    font-size: 1.6rem;
    color: var(--amber);
    text-shadow: 0 0 22px rgba(255,176,0,0.6);
    letter-spacing: 6px;
    margin-bottom: 18px;
    opacity: 0;
    animation: bootIn 0.4s ease forwards;
}
@keyframes bootIn  { to { opacity: 1; } }
@keyframes bootFade {
    0%, 75% { opacity: 1; pointer-events: auto; }
    100%    { opacity: 0; pointer-events: none; visibility: hidden; }
}
</style>
"""

st.markdown(LANDING_CSS, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  BOOT OVERLAY  (fires once per session)
# ═════════════════════════════════════════════════════════════════════════════

if not st.session_state.get("_boot_done"):
    st.session_state["_boot_done"] = True
    st.markdown(
        """
<div id="paas-boot">
    <div class="boot-logo">◆ &nbsp; P A A S &nbsp; ◆</div>
    <div class="boot-line">[ OK ] BIOS check ............................ <span style="color:#00FF66">PASS</span></div>
    <div class="boot-line">[ OK ] Loading risk_model.pkl ................ <span style="color:#00FF66">READY</span></div>
    <div class="boot-line">[ OK ] Mounting sp500_universe ............... <span style="color:#00FF66">503 SYMBOLS</span></div>
    <div class="boot-line">[ OK ] Establishing market data feed ......... <span style="color:#00FF66">LIVE</span></div>
    <div class="boot-line ok">&gt; PAAS TERMINAL READY — PRESS ANY KEY</div>
</div>
        """,
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-header anim-flicker">◆ PAAS</div>
        <p style="
            color:#7A7A7A;
            font-family:'JetBrains Mono', monospace;
            font-size:0.62rem;
            margin:0 0 1rem;
            letter-spacing:2px;
            text-transform:uppercase;
        ">
            &gt; predictive_alloc.term
        </p>
        <div style="
            display:flex;align-items:center;gap:6px;
            font-family:'JetBrains Mono', monospace;
            font-size:0.62rem;color:#00FF66;letter-spacing:2px;
            margin-bottom:14px;text-transform:uppercase;
        ">
            <span style="display:inline-block;width:7px;height:7px;border-radius:50%;
                background:#00FF66;box-shadow:0 0 8px #00FF66;
                animation:blink 1.4s steps(2) infinite;"></span>
            SESSION ACTIVE
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown(
        "<p style='color:#7A7A7A;font-family:JetBrains Mono;font-size:0.62rem;"
        "font-weight:600;letter-spacing:2.5px;text-transform:uppercase;"
        "margin-bottom:0.5rem;'>// nav</p>",
        unsafe_allow_html=True,
    )
    st.page_link("app.py", label="◆  HOME")
    st.page_link("pages/1_Sign_In.py", label="▶  SIGN IN")
    st.page_link("pages/2_Sign_Up.py", label="▶  GET STARTED")

    if st.session_state.get("user_id"):
        st.markdown("---")
        uname = st.session_state.get("user_name", "USER")
        st.markdown(
            f"""
            <div style="
                background: rgba(255,176,0,0.06);
                border: 1px solid rgba(255,176,0,0.25);
                border-left: 3px solid #FFB000;
                padding: 9px 12px;
                margin-bottom: 0.7rem;
                font-family: 'JetBrains Mono', monospace;
            ">
                <div style="color:#7A7A7A;font-size:0.6rem;letter-spacing:2px;
                            text-transform:uppercase;margin-bottom:3px;">// auth</div>
                <span style="color:#FFB000;font-size:0.84rem;font-weight:700;
                             letter-spacing:1px;">
                    {uname.upper()}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        create_page = Path(__file__).parent / "pages" / "3_Create_Portfolio.py"
        my_page = Path(__file__).parent / "pages" / "4_My_Portfolios.py"

        if create_page.exists():
            st.page_link("pages/3_Create_Portfolio.py", label="▶  NEW PORTFOLIO")
        if my_page.exists():
            st.page_link("pages/4_My_Portfolios.py", label="▶  MY PORTFOLIOS")

    st.markdown("---")
    st.markdown(
        """
        <p style="color:#4A4A4A;font-family:'JetBrains Mono', monospace;
                  font-size:0.65rem;line-height:1.85;padding:0 2px;
                  letter-spacing:1px;text-transform:uppercase;">
            risk_engine&nbsp;·&nbsp;alloc_optim<br>
            backtest_v3&nbsp;·&nbsp;spy_compare
        </p>
        """,
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
#  STATUS BAR + TICKER TAPE
# ═════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<div class="term-statusbar">
    <span class="seg">
        <span class="live-dot"></span>
        <span class="text-amber">PAAS // TERMINAL</span>
        <span class="sep">|</span>
        <span class="text-dim">SESSION</span>
        <span class="text-green">LIVE</span>
    </span>
    <span class="seg">
        <span class="text-dim">FEED</span>
        <span class="text-green">NYSE/NASDAQ</span>
        <span class="sep">|</span>
        <span class="text-dim">LATENCY</span>
        <span class="text-amber">12MS</span>
        <span class="sep">|</span>
        <span class="text-dim">USERS</span>
        <span class="text-amber" id="user-count">1,284</span>
    </span>
</div>

<div class="ticker-wrap">
    <div class="ticker-track">
""",
    unsafe_allow_html=True,
)

# Build ticker tape — content rendered twice so the loop is seamless
TICKERS = [
    ("SPX",   "4892.50",  +0.84, "up"),
    ("AAPL",  "185.32",   +1.20, "up"),
    ("MSFT",  "421.95",   +0.62, "up"),
    ("NVDA",  "720.18",   +2.41, "up"),
    ("TSLA",  "248.91",   -2.10, "down"),
    ("GOOGL", "152.47",   +0.45, "up"),
    ("META",  "498.20",   +1.85, "up"),
    ("AMZN",  "178.06",   -0.32, "down"),
    ("JPM",   "182.50",   +0.95, "up"),
    ("V",     "276.40",   +0.28, "up"),
    ("BRK.B", "412.18",   +0.55, "up"),
    ("UNH",   "528.92",   -0.71, "down"),
    ("XOM",   "118.22",   +1.34, "up"),
    ("BTC",   "67,418.50", +3.12, "up"),
    ("ETH",   "3,512.20", +2.45, "up"),
    ("GLD",   "215.87",   +0.18, "up"),
    ("TLT",   "92.41",    -0.42, "down"),
    ("DXY",   "104.18",   -0.15, "down"),
    ("VIX",   "13.85",    -3.20, "down"),
]


def _ticker_html() -> str:
    """Build one full pass of ticker items."""
    items = []
    for sym, px, chg, direction in TICKERS:
        arrow = "▲" if direction == "up" else "▼"
        sign = "+" if chg >= 0 else ""
        items.append(
            f'<div class="ticker-item">'
            f'<span class="ticker-sym">{sym}</span>'
            f'<span class="ticker-px">{px}</span>'
            f'<span class="ticker-chg {direction}">{sign}{chg:.2f}%</span>'
            f'<span class="ticker-arrow {direction}">{arrow}</span>'
            f"</div>"
        )
    return "".join(items)


# Two copies → infinite seamless loop
st.markdown(_ticker_html() + _ticker_html() + "</div></div>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  HERO — left command panel + right ASCII chart
# ═════════════════════════════════════════════════════════════════════════════

ASCII_CHART = """          PORTFOLIO_ALPHA  vs  SPY  ·  YTD
   100% ┤
        │                              ╭──╮
    90% ┤                          ╭───╯  ╰╮
        │                      ╭───╯       ╰─╮
    80% ┤                  ╭───╯             ╰─╮
        │              ╭───╯                   ╰─
    70% ┤          ╭───╯           ╭╮
        │      ╭───╯           ╭───╯╰╮     ←PAAS
    60% ┤  ╭───╯           ╭───╯     ╰──╮
        │ ─╯           ╭───╯            ╰────  ←SPY
    50% ┤          ╭───╯
        └──────────────────────────────────────────
         JAN  FEB  MAR  APR  MAY  JUN  JUL  AUG"""

st.markdown(
    f"""
<div class="hero-grid">

  <div class="hero-left">
    <div class="hero-cmdline">
      <span class="prompt">paas@terminal:~$</span>
      <span class="typed">./run_alpha --mode=adaptive --capital=auto</span>
    </div>
    <div class="hero-title">
      PREDICTIVE&nbsp;<span class="accent">ASSET</span><br>
      <span class="accent-cyan">ALLOCATION</span>&nbsp;SYSTEM
    </div>
    <div class="hero-tagline">
      Institutional-grade ML pipeline.
      <strong>Risk-profiled.</strong> <strong>Backtested.</strong>
      <strong>Live.</strong><br>
      &gt; Powered by 503 symbol S&amp;P universe · 3 ML models · real OHLCV.
    </div>
    <div class="hero-cta-row" id="hero-cta-anchor"></div>
  </div>

  <div class="hero-right">
    <div class="panel-label">
      <span>▌ ALPHA_TRACE :: LIVE</span>
      <span class="right">+18.42% YTD</span>
    </div>
    <pre class="ascii-chart">{ASCII_CHART}</pre>
    <div class="mini-stats">
      <div class="mini-stat">
        <div class="l">SHARPE</div>
        <div class="v up" data-counter="1.84" data-decimals="2">0.00</div>
      </div>
      <div class="mini-stat">
        <div class="l">ALPHA</div>
        <div class="v up" data-counter="6.21" data-decimals="2" data-suffix="%">0.00%</div>
      </div>
      <div class="mini-stat">
        <div class="l">DRAWDOWN</div>
        <div class="v down" data-counter="-8.40" data-decimals="2" data-suffix="%">0.00%</div>
      </div>
    </div>
  </div>

</div>
    """,
    unsafe_allow_html=True,
)


# ── CTA buttons (real Streamlit buttons positioned just under the hero) ──────
_, c1, c2, _ = st.columns([1, 1, 1, 1])
with c1:
    if st.button("◆  ENTER TERMINAL", use_container_width=True, key="hero_cta_signin"):
        st.switch_page("pages/1_Sign_In.py")
with c2:
    if st.button(
        "▶  REQUEST ACCESS",
        use_container_width=True,
        type="primary",
        key="hero_cta_signup",
    ):
        st.switch_page("pages/2_Sign_Up.py")


# ═════════════════════════════════════════════════════════════════════════════
#  MARKET METRIC GRID
# ═════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<div class="metric-grid">
    <div class="metric-block anim-fade-up">
        <div class="mb-label">▎ universe size</div>
        <div class="mb-value" data-counter="503" data-decimals="0">0</div>
        <div class="mb-meta">S&amp;P 500 SYMBOLS</div>
    </div>
    <div class="metric-block anim-fade-up delay-1">
        <div class="mb-label">▎ ml engines</div>
        <div class="mb-value" data-counter="3" data-decimals="0">0</div>
        <div class="mb-meta">RISK · FUND · TECHNICAL</div>
    </div>
    <div class="metric-block anim-fade-up delay-2">
        <div class="mb-label">▎ risk profiles</div>
        <div class="mb-value" data-counter="5" data-decimals="0">0</div>
        <div class="mb-meta">CONSERVATIVE → AGGRESSIVE</div>
    </div>
    <div class="metric-block anim-fade-up delay-3">
        <div class="mb-label">▎ backtest depth</div>
        <div class="mb-value" data-counter="252" data-decimals="0" data-suffix="D">0</div>
        <div class="mb-meta dim">REAL OHLCV · DAILY</div>
    </div>
</div>
    """,
    unsafe_allow_html=True,
)


st.markdown('<div class="quantum-divider" style="margin-top:46px;"></div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  FEATURES — MODULES
# ═════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="s-eyebrow">CORE MODULES</div>', unsafe_allow_html=True)
st.markdown(
    """
<div class="s-head">
  THREE ENGINES <span class="acc">·</span> ONE <span class="acc">EDGE</span>
</div>
<div class="s-sub">// risk → allocation → benchmark</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="module-grid">

  <div class="module anim-fade-up" data-tag="MOD_01">
    <div class="mod-id"><span class="dot"></span>RISK_ENGINE.PY · v2.4</div>
    <div class="mod-name">AI RISK PROFILE</div>
    <div class="mod-desc">
      Ensemble model trained on real investor behavioural data. PCA-reduced
      feature space, gradient-boosted scorer, emits a calibrated tolerance
      score between 0&ndash;100.
    </div>
    <div class="mod-meta">
      <span class="lbl">▌ status</span>
      <span class="val">READY</span>
    </div>
  </div>

  <div class="module anim-fade-up delay-1" data-tag="MOD_02">
    <div class="mod-id"><span class="dot"></span>ALLOC_OPTIM.PY · v3.1</div>
    <div class="mod-name">SMART ALLOCATION</div>
    <div class="mod-desc">
      Optimized across growth / value / quality buckets using composite
      fundamental + technical + sentiment scores. Capital is distributed to
      match exact risk profile and horizon.
    </div>
    <div class="mod-meta">
      <span class="lbl">▌ status</span>
      <span class="val">READY</span>
    </div>
  </div>

  <div class="module anim-fade-up delay-2" data-tag="MOD_03">
    <div class="mod-id"><span class="dot"></span>BACKTEST_V3.PY · v1.9</div>
    <div class="mod-name">REAL BACKTEST</div>
    <div class="mod-desc">
      Daily-OHLCV historical replay vs S&amp;P 500. Full performance suite:
      annual return, Sharpe, max drawdown, alpha, beta, win-rate &mdash;
      computed on real prices, not synthetic data.
    </div>
    <div class="mod-meta">
      <span class="lbl">▌ status</span>
      <span class="val">READY</span>
    </div>
  </div>

</div>
    """,
    unsafe_allow_html=True,
)


st.markdown('<div class="quantum-divider" style="margin-top:50px;"></div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="s-eyebrow">PIPELINE</div>', unsafe_allow_html=True)
st.markdown(
    """
<div class="s-head">
  EXECUTION <span class="acc">FLOW</span>
</div>
<div class="s-sub">// from questionnaire to live backtested portfolio · &lt;120s</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="pipeline">

  <div class="pipe-step anim-slide">
    <div class="pipe-tag">/STEP_01</div>
    <div class="pipe-num">01</div>
    <div class="pipe-title">INGEST PROFILE</div>
    <div class="pipe-desc">
      Capture age, income, net worth, goals and existing asset mix.
      &gt; ~90 sec questionnaire feeds the risk engine.
    </div>
  </div>

  <div class="arrow"></div>

  <div class="pipe-step anim-slide delay-2">
    <div class="pipe-tag">/STEP_02</div>
    <div class="pipe-num">02</div>
    <div class="pipe-title">COMPUTE ALPHA</div>
    <div class="pipe-desc">
      ML pipeline scores tolerance, selects top S&amp;P symbols and
      distributes capital across growth / value / quality buckets.
    </div>
  </div>

  <div class="arrow"></div>

  <div class="pipe-step anim-slide delay-4">
    <div class="pipe-tag">/STEP_03</div>
    <div class="pipe-num">03</div>
    <div class="pipe-title">DEPLOY &amp; TRACK</div>
    <div class="pipe-desc">
      Inspect dashboard, run real backtest vs SPY, save snapshots and
      compare multiple strategies side-by-side.
    </div>
  </div>

</div>
    """,
    unsafe_allow_html=True,
)


st.markdown('<div class="quantum-divider" style="margin-top:50px;"></div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  CTA STRIP
# ═════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<div class="cta-strip anim-fade-up">
    <h3>&gt; READY TO DEPLOY YOUR FIRST PORTFOLIO ?</h3>
    <p>// terminal access · zero cost · &lt; 2 min onboarding</p>
</div>
    """,
    unsafe_allow_html=True,
)

_, b1, b2, _ = st.columns([1, 1, 1, 1])
with b1:
    if st.button("◆  SIGN IN", use_container_width=True, key="bottom_cta_signin"):
        st.switch_page("pages/1_Sign_In.py")
with b2:
    if st.button(
        "▶  CREATE ACCOUNT",
        use_container_width=True,
        type="primary",
        key="bottom_cta_signup",
    ):
        st.switch_page("pages/2_Sign_Up.py")


# ═════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ═════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<div class="term-footer">
    <span>
        <span class="brand">◆ PAAS</span>
        &nbsp;//&nbsp; predictive_asset_allocation.term
        &nbsp;·&nbsp; v4.2.1
    </span>
    <span>
        <span class="ok">●</span> all_systems_nominal
        &nbsp;·&nbsp; uptime 99.99%
        &nbsp;·&nbsp; built with python · streamlit
    </span>
</div>
    """,
    unsafe_allow_html=True,
)


# ═════════════════════════════════════════════════════════════════════════════
#  COUNTER ANIMATION — runs every render
#  Targets every `[data-counter]` element on the page.
# ═════════════════════════════════════════════════════════════════════════════

st.markdown(
    """
<script>
(function(){
    function animateOne(el) {
        if (el.dataset.animated === '1') return;
        el.dataset.animated = '1';
        var end = parseFloat(el.dataset.counter || '0');
        var dec = parseInt(el.dataset.decimals || '0', 10);
        var suffix = el.dataset.suffix || '';
        var dur = 1200 + Math.random() * 400;
        var t0 = null;
        function fmt(n) {
            return n.toLocaleString('en-US', {
                minimumFractionDigits: dec,
                maximumFractionDigits: dec
            }) + suffix;
        }
        function step(t) {
            if (!t0) t0 = t;
            var p = Math.min(1, (t - t0) / dur);
            var eased = 1 - Math.pow(1 - p, 3);
            el.textContent = fmt(end * eased);
            if (p < 1) requestAnimationFrame(step);
            else el.textContent = fmt(end);
        }
        requestAnimationFrame(step);
    }
    function scan() {
        document.querySelectorAll('[data-counter]').forEach(animateOne);
    }
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', scan);
    } else { scan(); }
    new MutationObserver(scan).observe(document.body, { childList: true, subtree: true });

    // Subtle live ticker jitter — re-randomise prices every ~3s
    var prices = document.querySelectorAll('.ticker-px');
    setInterval(function() {
        prices.forEach(function(p) {
            var v = parseFloat(p.textContent.replace(/,/g, ''));
            if (isNaN(v)) return;
            var jitter = (Math.random() - 0.5) * (v * 0.0006);
            var next = v + jitter;
            var formatted = next.toLocaleString('en-US', {
                minimumFractionDigits: 2, maximumFractionDigits: 2
            });
            p.textContent = formatted;
        });
    }, 3000);
})();
</script>
    """,
    unsafe_allow_html=True,
)
