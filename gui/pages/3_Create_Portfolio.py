"""
Create Portfolio — Multi-page PAAS sub-page

Mirrors the core flow of app.py with three additions:
  • Auth guard (redirects unauthenticated visitors to Sign In)
  • Per-user sidebar with navigation and sign-out
  • "Save Portfolio" button that persists results to MongoDB
"""

# =============================================================================
# SYS.PATH SETUP — must come before ANY other imports so that the `gui`
# package (and its siblings) are resolvable when Streamlit executes this file.
# =============================================================================

import os
import sys
from pathlib import Path
from composite.regime import detect_market_regime
from composite.explain import explain_portfolio_stocks
from gui.core.data_loader import load_fundamental_model, load_technical_model
sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# =============================================================================
# STUB CLASSES — must be defined *before* pickling/unpickling the risk model
# so that pickle can locate the class definitions during load.
# =============================================================================


class PCABasedRiskScorer:
    """Stub that satisfies pickle's class-lookup for the risk model."""

    def __init__(self, df=None):
        self.df = df


class EmpiricalCorrelationScorer:
    """Stub that satisfies pickle's class-lookup for the risk model."""

    def __init__(self, df=None):
        self.df = df


# =============================================================================
# STANDARD IMPORTS
# =============================================================================

import streamlit as st

from gui.components import (
    render_backtest_chart,
    render_beat_spy_badge,
    render_header,
    render_holdings_pie,
    render_holdings_table,
    render_metrics_comparison,
    render_monte_carlo_chart,
    render_performance_metrics,
    render_portfolio_summary,
    render_questionnaire,
    render_risk_gauge,
    render_risk_metrics_row,
    render_section_header,
    render_sector_allocation,
    render_stress_scenario_details,
)
from gui.core import (
    build_investor_portfolio,
    build_model_features,
    calculate_real_backtest,
    get_bucket_config,
    get_enhanced_investor_params,
    load_daily_prices,
    load_risk_model,
    predict_risk_score,
    run_monte_carlo,
)
from gui.database import save_portfolio
from gui.styles import get_custom_css

# =============================================================================
# PAGE CONFIGURATION — must be the very first Streamlit call in the script.
# =============================================================================

st.set_page_config(
    page_title="PAAS | Create Portfolio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Apply the shared cyberpunk theme at module level so it is in the DOM even
# when st.stop() is called early (e.g. auth guard).
st.markdown(get_custom_css(), unsafe_allow_html=True)


# =============================================================================
# HELPERS
# =============================================================================


def _render_sidebar() -> None:
    """Render the authenticated user's navigation sidebar (terminal style)."""
    with st.sidebar:
        st.markdown('<div class="sidebar-header">◆ PAAS</div>', unsafe_allow_html=True)
        st.markdown(
            "<p style='color:#7A7A7A;font-family:JetBrains Mono;font-size:0.62rem;"
            "letter-spacing:2px;text-transform:uppercase;margin:0 0 0.8rem;'>"
            "&gt; portfolio.term</p>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        uname = st.session_state.get('user_name', 'USER')
        uemail = st.session_state.get('user_email', '')
        st.markdown(
            f"""<div style="
                background: rgba(255,176,0,0.06);
                border: 1px solid rgba(255,176,0,0.25);
                border-left: 3px solid #FFB000;
                padding: 9px 12px;
                margin-bottom: 0.7rem;
                font-family: 'JetBrains Mono', monospace;
            ">
                <div style="color:#7A7A7A;font-size:0.6rem;letter-spacing:2px;
                            text-transform:uppercase;margin-bottom:3px;">// auth</div>
                <div style="color:#FFB000;font-size:0.86rem;font-weight:700;
                            letter-spacing:1px;">{uname.upper()}</div>
                <div style="color:#7A7A7A;font-size:0.65rem;margin-top:2px;
                            letter-spacing:0.8px;">{uemail}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        st.page_link(
            "pages/3_Create_Portfolio.py",
            label="▶  NEW PORTFOLIO",
        )
        st.page_link(
            "pages/4_My_Portfolios.py",
            label="▶  MY PORTFOLIOS",
        )

        st.markdown("---")
        st.toggle(
            "MACRO REGIME TILTING",
            value=True,
            key="use_regime",
            help="Dynamically shifts Fundamental/Technical weights and adds a 25% defensive cash/T-bill sleeve in Risk-Off regimes.",
        )
        st.markdown("---")
        if st.button("◆  TERMINATE SESSION", use_container_width=True):
            for key in [
                "user_id",
                "user_email",
                "user_name",
                "risk_score",
                "portfolio_result",
                "backtest_result",
            ]:
                st.session_state.pop(key, None)
            st.switch_page("app.py")


def _init_session_state() -> None:
    """Ensure required session-state keys exist."""
    defaults = {
        "risk_score": None,
        "portfolio_result": None,
        "backtest_result": None,
        "run_portfolio": False,
        "portfolio_saved": False,
        "regime_info": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _generate_portfolio(user_inputs) -> None:
    """
    Run the full portfolio-generation pipeline and store results in
    st.session_state.  Called once per questionnaire submission.
    """
    # ── Step 1 · Map raw questionnaire answers to model features ─────────
    features = build_model_features(
        age=user_inputs["age"],
        education=user_inputs["education"],
        occupation=user_inputs["occupation"],
        income_range=user_inputs["income"],
        networth_range=user_inputs["networth"],
        assets_range=user_inputs["assets"],
        has_emergency=user_inputs["has_emergency"],
        has_savings=user_inputs["has_savings"],
        has_mutual=user_inputs["has_mutual"],
        has_retirement=user_inputs["has_retirement"],
    )

    # ── Step 2 · Load risk model and predict investor risk score ─────────
    risk_model, feature_names = load_risk_model()
    # feature_names can be None when model loading fails; predict_risk_score
    # handles empty lists by returning the neutral fallback score of 50.
    risk_score = predict_risk_score(features, risk_model, feature_names or [])
    st.session_state.risk_score = risk_score

    # ── Step 3 · Load prices & detect live macro regime ──────────────────
    daily_prices, spy_daily = load_daily_prices()
    use_regime = st.session_state.get("use_regime", True)

    if use_regime and not spy_daily.empty:
        regime_info = detect_market_regime(spy_daily)
    else:
        regime_info = {
            "regime": "Neutral",
            "fund_weight": 0.50,
            "tech_weight": 0.50,
            "equity_exposure": 1.00,
            "sma200_ratio": 1.0,
            "vol_63d": 0.15,
            "dd_126d": 0.0,
        }
    st.session_state.regime_info = regime_info

    # ── Step 4 · Build portfolio with regime-adjusted exposure ───────────
    eq_exp = regime_info["equity_exposure"]
    equity_capital = user_inputs["capital"] * eq_exp
    cash_capital = user_inputs["capital"] - equity_capital

    portfolio = build_investor_portfolio(
        risk_score=risk_score,
        capital=equity_capital,
        use_enhanced=True,
        use_sentiment=True,
        fund_weight=regime_info["fund_weight"],
        tech_weight=regime_info["tech_weight"],
        equity_exposure=regime_info["equity_exposure"],
    )

    if "error" in portfolio:
        st.error(f"Portfolio Error: {portfolio['error']}")
        st.session_state.portfolio_result = None
        st.session_state.backtest_result = None
        return

    st.session_state.portfolio_result = portfolio
    st.session_state.portfolio_saved = False

    # ── Step 5 · Calculate real backtest ─────────────────────────────────
    if not daily_prices.empty and not spy_daily.empty:
        backtest = calculate_real_backtest(
            portfolio=portfolio,
            daily_prices=daily_prices,
            spy_daily=spy_daily,
            start_date="2024-01-01",
        )
        st.session_state.backtest_result = backtest
    else:
        st.session_state.backtest_result = None

def _render_regime_section(regime_info: dict | None) -> None:
    """Render the live Macro Regime status bar."""
    if not regime_info:
        return
    render_section_header("MACRO REGIME")
    r_name = regime_info["regime"].upper()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("REGIME", r_name)
    c2.metric("SPY / 200-SMA", f"{regime_info['sma200_ratio']:.2f}x")
    c3.metric("63D REALIZED VOL", f"{regime_info['vol_63d']:.1%}")
    c4.metric(
        "MODEL BLEND / EQ",
        f"{int(regime_info['fund_weight']*100)}/{int(regime_info['tech_weight']*100)} · {regime_info['equity_exposure']:.0%}",
    )
    st.markdown('<div class="quantum-divider"></div>', unsafe_allow_html=True)

def _render_risk_section(
    risk_score: float, category: str, equity_pct: float, buckets
) -> None:
    """Render the Risk Assessment section."""
    render_section_header("RISK ASSESSMENT")

    col1, col2 = st.columns([1, 2])
    with col1:
        render_risk_gauge(risk_score, category)
    with col2:
        render_risk_metrics_row(risk_score, category, equity_pct, buckets)

    st.markdown('<div class="quantum-divider"></div>', unsafe_allow_html=True)


def _render_allocation_section(portfolio) -> None:
    """Render the Portfolio Allocation section."""
    render_section_header("PORTFOLIO ALLOCATION")

    col1, col2 = st.columns([1, 2])
    with col1:
        render_holdings_pie(portfolio)
    with col2:
        render_holdings_table(portfolio)
    _render_explainability_section(portfolio)

    st.markdown("<br>", unsafe_allow_html=True)
    
    if portfolio.get('sector_allocation'):
        render_sector_allocation(portfolio)
        st.markdown("<br>", unsafe_allow_html=True)
    
    render_portfolio_summary(portfolio)

    st.markdown('<div class="quantum-divider"></div>', unsafe_allow_html=True)

def _render_explainability_section(portfolio: dict) -> None:
    """Render per-stock SHAP feature drivers for the selected equity holdings."""
    equity_tickers = [
        a["ticker"]
        for a in portfolio.get("allocations", [])
        if a.get("type") == "Equity"
    ]
    if not equity_tickers:
        return

    with st.expander("🔍 WHY THESE STOCKS? (ML FEATURE DRIVERS)", expanded=False):
        fund_model, fund_features, fund_df = load_fundamental_model()
        tech_model, tech_features, tech_df = load_technical_model()

        explanations = explain_portfolio_stocks(
            tickers=equity_tickers,
            fund_model=fund_model,
            fund_features=fund_features,
            fund_df=fund_df,
            tech_model=tech_model,
            tech_features=tech_features,
            tech_df=tech_df,
            top_k=3,
        )

        if not explanations:
            st.info("Install `shap` (`pip install shap`) to view per-stock ML feature drivers.")
            return

        selected = st.selectbox(
            "Select Holding to Inspect",
            options=list(explanations.keys()),
            key="shap_ticker_select",
        )
        drivers = explanations[selected]

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**FUNDAMENTAL DRIVERS**")
            for d in drivers.get("fundamental", []):
                sign = "+" if d["shap"] >= 0 else ""
                color = "green" if d["shap"] >= 0 else "red"
                st.markdown(f"- **{d['feature']}**: :{color}[{sign}{d['shap']:.4f}]")
        with c2:
            st.markdown("**TECHNICAL DRIVERS**")
            for d in drivers.get("technical", []):
                sign = "+" if d["shap"] >= 0 else ""
                color = "green" if d["shap"] >= 0 else "red"
                st.markdown(f"- **{d['feature']}**: :{color}[{sign}{d['shap']:.4f}]")

def _render_performance_section(backtest, portfolio, capital) -> None:
    """Render the Performance vs S&P 500 section."""
    render_section_header("PERFORMANCE vs S&P 500")

    if backtest and backtest.get("n_periods", 0) > 0:
        render_beat_spy_badge(backtest)
        render_backtest_chart(backtest)
        render_performance_metrics(backtest)
        st.markdown("<br>", unsafe_allow_html=True)
        render_metrics_comparison(backtest)
        
        # ── Illustrative Scenario Ranges (Monte Carlo) ────────────────────
        st.markdown("<br>", unsafe_allow_html=True)

        n_periods = backtest.get("n_periods", 0)
        render_section_header("SCENARIO RANGES (ILLUSTRATIVE MONTE CARLO)")

        if n_periods < 252:
            st.info(
                f"Scenario projections require at least 1 full year (252 trading days) "
                f"of matured backtest history (current window: {n_periods} days)."
            )
        else:
            annual_return = backtest.get("annual_return", 0.10)
            annual_vol = backtest.get("annual_volatility", 0.20)
            spy_return = backtest.get("spy_annual_return", 0.10)

            port_cumulative = backtest.get("cumulative_portfolio")
            spy_cumulative = backtest.get("cumulative_spy")

            portfolio_returns = None
            spy_returns_arr = None
            if port_cumulative is not None and spy_cumulative is not None:
                portfolio_returns = port_cumulative.pct_change().dropna().values
                spy_returns_arr = spy_cumulative.pct_change().dropna().values

            spy_vol = backtest.get("spy_annual_volatility")
            if spy_vol is None:
                spy_vol = (
                    float(np.std(spy_returns_arr) * np.sqrt(252))
                    if spy_returns_arr is not None and len(spy_returns_arr) >= 30
                    else 0.15
                )

            n_months = min(max(n_periods // 21, 1), 120)

            mc_result = run_monte_carlo(
                initial_capital=capital,
                annual_return=annual_return,
                annual_vol=annual_vol,
                spy_return=spy_return,
                spy_vol=spy_vol,
                n_simulations=10000,
                time_horizons=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                n_months=n_months,
                correlation=0.5,
                tier="conservative",
                portfolio_returns=portfolio_returns,
                spy_returns=spy_returns_arr,
            )

            t_df = mc_result.get("params", {}).get("t_df", 5.0)
            cash_w = backtest.get("cash_weight", 0.0)
            st.caption(
                f"Illustrative scenario ranges (not predictive probabilities) calibrated from "
                f"{n_periods} trading days (~{n_months} months) of cash- and cost-adjusted "
                f"backtest returns (cash sleeve: {cash_w:.1f}%, Student-t df={t_df:.1f})."
            )

            backtest_data = (
                {"cumulative": backtest["cumulative_portfolio"]}
                if backtest.get("cumulative_portfolio") is not None
                else None
            )
            render_monte_carlo_chart(mc_result, backtest_data=backtest_data)

            with st.expander("📉 Stress Scenario Details (Fixed Historical Shock Templates)"):
                render_stress_scenario_details(mc_result)
    else:
        st.warning(
            "⚠️ Backtest data not available. "
            "Please ensure price data is loaded correctly."
        )


def _render_save_button(
    portfolio,
    backtest,
    risk_score: float,
    category: str,
    capital: float,
) -> None:
    """
    Render the centered Save Portfolio button and handle the save action.

    Uses st.session_state['portfolio_saved'] to show a persistent success
    banner without requiring another click.
    """
    st.markdown('<div class="quantum-divider"></div>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # Persistent success/error banners (survive reruns)
    if st.session_state.get("save_error"):
        st.error(f"Failed to save: {st.session_state.pop('save_error')}")

    if st.session_state.get("portfolio_saved"):
        st.success(
            "✅ Portfolio saved! View it in **My Portfolios**.",
        )

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        button_label = (
            "✔ Already Saved"
            if st.session_state.get("portfolio_saved")
            else "💾 Save Portfolio"
        )
        if st.button(
            button_label,
            use_container_width=True,
            key="save_portfolio_btn",
            disabled=bool(st.session_state.get("portfolio_saved")),
        ):
            result = save_portfolio(
                user_id=st.session_state.user_id,
                portfolio=portfolio,
                risk_score=risk_score,
                risk_category=category,
                capital=capital,
                backtest=backtest or {},
            )
            if result["success"]:
                st.session_state.portfolio_saved = True
                st.rerun()
            else:
                st.session_state["save_error"] = result.get("error", "Unknown error")
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)


# =============================================================================
# TERMINAL LOADING OVERLAY
# A full-viewport boot-style screen shown while the generation pipeline runs.
# CSS-only — staggered fade-ins, scrolling shimmer bar, blinking cursor.
# =============================================================================

_LOADING_OVERLAY_HTML = r"""
<style>
#paas-gen-overlay {
    position: fixed; inset: 0;
    background:
        radial-gradient(ellipse 800px 600px at 50% 50%, rgba(255,176,0,0.05) 0%, transparent 70%),
        repeating-linear-gradient(0deg,
            rgba(255,176,0,0.025) 0px, rgba(255,176,0,0.025) 1px,
            transparent 1px, transparent 3px),
        #000000;
    z-index: 9998;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
    color: #FFB000;
    animation: ovrFadeIn 0.25s ease both;
}
@keyframes ovrFadeIn { from { opacity: 0; } to { opacity: 1; } }

#paas-gen-overlay .gen-frame {
    width: min(640px, 90vw);
    padding: 32px 30px 28px;
    border: 1px solid #FFB000;
    background: rgba(0,0,0,0.92);
    position: relative;
    box-shadow:
        0 0 0 1px rgba(255,176,0,0.18),
        0 0 80px rgba(255,176,0,0.18),
        inset 0 0 100px rgba(255,176,0,0.05);
}
#paas-gen-overlay .gen-frame::before {
    content: '◆  PAAS · PORTFOLIO_ENGINE  ◆';
    position: absolute;
    top: -10px; left: 18px;
    background: #000;
    padding: 0 12px;
    font-size: 0.65rem;
    letter-spacing: 3px;
    color: #FFB000;
    text-shadow: 0 0 10px rgba(255,176,0,0.6);
}
#paas-gen-overlay .gen-frame::after {
    content: 'PID /7f3a2c';
    position: absolute;
    top: -10px; right: 20px;
    background: #000;
    padding: 0 10px;
    font-size: 0.6rem;
    letter-spacing: 2.5px;
    color: #00FF66;
}

#paas-gen-overlay .gen-title {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #FFB000;
    text-shadow: 0 0 18px rgba(255,176,0,0.55);
    margin: 4px 0 4px;
    animation: ovrSlide 0.4s ease 0.05s both;
}
#paas-gen-overlay .gen-sub {
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    color: #7A7A7A;
    text-transform: uppercase;
    margin: 0 0 22px;
    animation: ovrSlide 0.4s ease 0.15s both;
}
@keyframes ovrSlide {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

#paas-gen-overlay .gen-bar-wrap {
    position: relative;
    width: 100%;
    height: 6px;
    background: rgba(255,176,0,0.08);
    border: 1px solid rgba(255,176,0,0.22);
    margin: 4px 0 22px;
    overflow: hidden;
}
#paas-gen-overlay .gen-bar-fill {
    position: absolute; top: 0; bottom: 0;
    width: 35%;
    background: linear-gradient(90deg, transparent, #FFB000, #00E5FF, #FFB000, transparent);
    box-shadow: 0 0 14px rgba(255,176,0,0.6);
    animation: ovrBar 1.6s ease-in-out infinite;
}
@keyframes ovrBar {
    0%   { left: -40%; }
    50%  { left: 50%; }
    100% { left: 110%; }
}

#paas-gen-overlay .gen-log {
    font-size: 0.78rem;
    letter-spacing: 1px;
    line-height: 1.85;
    color: #E8E8E8;
}
#paas-gen-overlay .gen-line {
    display: flex; gap: 10px;
    opacity: 0;
    animation: lineIn 0.35s ease forwards;
}
#paas-gen-overlay .gen-line .step { color: #00E5FF; min-width: 56px; }
#paas-gen-overlay .gen-line .msg  { color: #E8E8E8; flex: 1; }
#paas-gen-overlay .gen-line .ok   { color: #00FF66; text-shadow: 0 0 6px rgba(0,255,102,0.45); }
#paas-gen-overlay .gen-line:nth-child(1) { animation-delay: 0.20s; }
#paas-gen-overlay .gen-line:nth-child(2) { animation-delay: 0.55s; }
#paas-gen-overlay .gen-line:nth-child(3) { animation-delay: 0.90s; }
#paas-gen-overlay .gen-line:nth-child(4) { animation-delay: 1.25s; }
#paas-gen-overlay .gen-line:nth-child(5) { animation-delay: 1.60s; }
#paas-gen-overlay .gen-line:nth-child(6) { animation-delay: 1.95s; }
#paas-gen-overlay .gen-line:nth-child(7) { animation-delay: 2.30s; }
@keyframes lineIn {
    from { opacity: 0; transform: translateX(-10px); }
    to   { opacity: 1; transform: translateX(0); }
}

#paas-gen-overlay .gen-prompt {
    margin-top: 18px;
    font-size: 0.78rem;
    color: #FFB000;
    letter-spacing: 1.5px;
    opacity: 0;
    animation: ovrSlide 0.4s ease 2.6s both;
}
#paas-gen-overlay .gen-prompt .cursor {
    display: inline-block;
    width: 8px; height: 0.95em;
    background: #FFB000;
    vertical-align: text-bottom;
    margin-left: 4px;
    box-shadow: 0 0 10px #FFB000;
    animation: ovrBlink 1s steps(2) infinite;
}
@keyframes ovrBlink {
    0%, 50% { opacity: 1; }
    51%, 100% { opacity: 0; }
}

#paas-gen-overlay .gen-foot {
    margin-top: 20px;
    padding-top: 12px;
    border-top: 1px dashed rgba(255,176,0,0.18);
    display: flex; justify-content: space-between;
    font-size: 0.62rem;
    letter-spacing: 1.5px;
    color: #7A7A7A;
    text-transform: uppercase;
}
#paas-gen-overlay .gen-foot .ok { color: #00FF66; }
</style>

<div id="paas-gen-overlay">
  <div class="gen-frame">
    <div class="gen-title">// COMPUTING_ALPHA</div>
    <div class="gen-sub">&gt; engaging ml pipeline · please stand by</div>
    <div class="gen-bar-wrap"><div class="gen-bar-fill"></div></div>
    <div class="gen-log">
      <div class="gen-line"><span class="step">[1/7]</span><span class="msg">loading model predictions ...</span><span class="ok">OK</span></div>
      <div class="gen-line"><span class="step">[2/7]</span><span class="msg">analyzing market sentiment ...</span><span class="ok">OK</span></div>
      <div class="gen-line"><span class="step">[3/7]</span><span class="msg">computing composite scores ...</span><span class="ok">OK</span></div>
      <div class="gen-line"><span class="step">[4/7]</span><span class="msg">loading price history (OHLCV) ...</span><span class="ok">OK</span></div>
      <div class="gen-line"><span class="step">[5/7]</span><span class="msg">computing stock risk vectors ...</span><span class="ok">OK</span></div>
      <div class="gen-line"><span class="step">[6/7]</span><span class="msg">building portfolio allocations ...</span><span class="ok">OK</span></div>
      <div class="gen-line"><span class="step">[7/7]</span><span class="msg">backtesting vs S&amp;P 500 ...</span><span class="ok">OK</span></div>
    </div>
    <div class="gen-prompt">paas@engine:~$ ./optimize --finalize<span class="cursor"></span></div>
    <div class="gen-foot">
      <span>▌ engine&nbsp;&nbsp;<span class="ok">active</span></span>
      <span>▌ simulations&nbsp;&nbsp;<span class="ok">10,000</span></span>
      <span>▌ universe&nbsp;&nbsp;<span class="ok">503 sym</span></span>
    </div>
  </div>
</div>
"""


# =============================================================================
# MAIN APPLICATION
# =============================================================================


def main() -> None:
    """
    Main page logic.

    Execution order:
      1. Auth guard — redirect unauthenticated users before rendering anything.
      2. Sidebar — user card + navigation + sign-out.
      3. Header — branding banner.
      4. Questionnaire — investor profiling form (always visible).
      5. Pipeline — runs when the generate button is clicked.
      6. Results — risk gauge, portfolio allocation, backtest chart.
      7. Save button — persist the generated portfolio to MongoDB.
    """

    # ── 1 · Auth guard ────────────────────────────────────────────────────
    if not st.session_state.get("user_id"):
        st.warning("🔒 Please sign in to access this page.")
        if st.button("Go to Sign In"):
            st.switch_page("pages/1_Sign_In.py")
        st.stop()

    # ── 2 · Sidebar ───────────────────────────────────────────────────────
    _render_sidebar()

    # ── 3 · Header ────────────────────────────────────────────────────────
    render_header()

    # ── 4 · Session state ─────────────────────────────────────────────────
    _init_session_state()

    # ── 5 · Questionnaire ─────────────────────────────────────────────────
    # render_questionnaire() renders the full form and sets
    # st.session_state.run_portfolio = True before calling st.rerun(),
    # so the pipeline block below will execute on the next script run.
    user_inputs = render_questionnaire()

    # ── 6 · Pipeline ──────────────────────────────────────────────────────
    if st.session_state.get("run_portfolio", False):
        # Reset the flag immediately so it does not fire again on the next
        # rerun that displays the results.
        st.session_state.run_portfolio = False

        # Custom terminal-themed loading overlay covers the viewport while
        # the (blocking) generation pipeline runs. The default Streamlit
        # spinners and "Running fn()" status are hidden globally via CSS.
        overlay_slot = st.empty()
        overlay_slot.markdown(_LOADING_OVERLAY_HTML, unsafe_allow_html=True)

        try:
            _generate_portfolio(user_inputs)
        finally:
            # Clear the overlay so results render unobstructed.
            overlay_slot.empty()

    # ── 7 · Pull results from session state ───────────────────────────────
    portfolio = st.session_state.get("portfolio_result")
    backtest = st.session_state.get("backtest_result")
    risk_score = st.session_state.get("risk_score")

    # ── 8 · Render results ────────────────────────────────────────────────
    if portfolio and "allocations" in portfolio:
        # Derive display parameters from the risk score.
        params = get_enhanced_investor_params(risk_score)
        bucket_config = get_bucket_config(risk_score)
        category = params.get("category", "Unknown")
        equity_pct = portfolio.get("equity_weight", params.get("base_equity", 0) * 100)
        buckets = bucket_config.get("buckets", [])
        _render_regime_section(st.session_state.get("regime_info"))
        _render_risk_section(risk_score, category, equity_pct, buckets)
        _render_allocation_section(portfolio)
        _render_performance_section(backtest, portfolio, user_inputs["capital"])

        # ── 9 · Save button ───────────────────────────────────────────────
        _render_save_button(
            portfolio=portfolio,
            backtest=backtest,
            risk_score=risk_score,
            category=category,
            capital=user_inputs["capital"],
        )

    elif risk_score is not None and portfolio is None:
        # Generation was attempted but the pipeline returned an error.
        st.error(
            "⚠️ Failed to generate portfolio. "
            "Please check that all data files are available and try again."
        )

    else:
        # No generation has been triggered yet — show a helpful prompt.
        st.markdown("<br>", unsafe_allow_html=True)
        st.info(
            "👆 Fill in the investor questionnaire above and click "
            "**🚀 GENERATE PORTFOLIO** to build your personalised allocation."
        )


# =============================================================================
# ENTRY POINT
# Streamlit executes multi-page scripts at module scope, so we call main()
# unconditionally rather than guarding with `if __name__ == "__main__"`.
# =============================================================================

main()
