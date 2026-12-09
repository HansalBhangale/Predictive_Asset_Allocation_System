"""
Portfolio Service — Framework-agnostic portfolio generation & SHAP explainability.

Uses preloaded models and market data from `services.data_registry.registry`
with zero Streamlit dependencies.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from composite.explain import explain_portfolio_stocks
from composite.portfolio_enhanced import (
    build_portfolio_enhanced,
    calculate_bucket_weights,
    get_enhanced_params,
    load_bond_scores,
)
from composite.regime import detect_market_regime
from composite.scorer import compute_composite_scores
from composite.stock_risk import compute_stock_risk_scores
from services.data_registry import (
    DataRegistry,
    predict_risk_score,
    predict_stock_scores,
    registry as default_registry,
)
from services.mappings import build_model_features

logger = logging.getLogger(__name__)


def load_model_predictions(
    reg: DataRegistry = default_registry,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Generate fundamental and technical model predictions for all stocks."""
    if not reg.is_loaded:
        reg.load_all()

    fund_scores: Dict[str, float] = {}
    tech_scores: Dict[str, float] = {}

    if reg.fund_model and reg.fund_features and not reg.fund_df.empty:
        fund_scores = predict_stock_scores(reg.fund_df, reg.fund_model, reg.fund_features)

    if reg.tech_model and reg.tech_features and not reg.tech_df.empty:
        tech_scores = predict_stock_scores(reg.tech_df, reg.tech_model, reg.tech_features)

    return fund_scores, tech_scores


def load_sentiment_scores(
    tickers: Optional[List[str]] = None,
    base_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Load real-time stock sentiment scores via Marketaux + FinBERT if configured."""
    if not tickers:
        return {}

    root = base_path or default_registry.base_path
    for env_path in [root / "sentiment" / ".env", root / "gui" / "sentiment" / ".env", root / ".env"]:
        try:
            from dotenv import load_dotenv
            if env_path.exists():
                load_dotenv(env_path)
                break
        except ImportError:
            pass

    api_key = os.environ.get("MARKETAUX_API_KEY", "")
    if not api_key:
        return {}

    try:
        from sentiment.run_sentiment import get_stock_sentiment
        return get_stock_sentiment(tickers, use_cache=True, max_per_stock=5)
    except Exception as exc:
        logger.warning("Sentiment fetch skipped: %s", exc)
        return {}


def fetch_portfolio_sentiments(
    stock_tickers: List[str],
    bond_tickers: List[str],
    base_path: Optional[Path] = None,
) -> Dict[str, float]:
    """
    Fetch sentiment scores (0-100) for final portfolio holdings.
    Fallback chain: Yahoo + FinBERT -> Marketaux API -> local CSV -> neutral (50.0).
    """
    results: Dict[str, float] = {}
    root = base_path or default_registry.base_path

    # 1. Yahoo Finance + FinBERT
    try:
        from sentiment.yahoo_sentiment import (
            get_bond_sentiment_yahoo,
            get_stock_sentiment_yahoo,
        )
        if stock_tickers:
            results.update(get_stock_sentiment_yahoo(stock_tickers, max_per_stock=5))
        if bond_tickers:
            results.update(get_bond_sentiment_yahoo(bond_tickers))
        if results:
            return results
    except Exception as exc:
        logger.debug("Yahoo Finance sentiment unavailable: %s", exc)

    # 2. Marketaux API
    for env_path in [root / "sentiment" / ".env", root / "gui" / "sentiment" / ".env", root / ".env"]:
        try:
            from dotenv import load_dotenv
            if env_path.exists():
                load_dotenv(env_path)
                break
        except ImportError:
            pass

    if os.environ.get("MARKETAUX_API_KEY", ""):
        try:
            from sentiment.run_sentiment import (
                get_bond_sentiment_scores,
                get_stock_sentiment,
            )
            if stock_tickers:
                results.update(get_stock_sentiment(stock_tickers, use_cache=True, max_per_stock=3))
            if bond_tickers:
                results.update(get_bond_sentiment_scores(bond_tickers, use_cache=True))
            if results:
                return results
        except Exception as exc:
            logger.debug("Marketaux sentiment unavailable: %s", exc)

    # 3. Precomputed CSV fallback
    for csv_path, target_tickers in [
        (root / "output" / "stock_sentiment.csv", stock_tickers),
        (root / "output" / "bond_sentiment.csv", bond_tickers),
    ]:
        if target_tickers and csv_path.exists():
            try:
                sdf = pd.read_csv(csv_path)
                if {"ticker", "sentiment_score"}.issubset(sdf.columns):
                    csv_map = dict(zip(sdf["ticker"], sdf["sentiment_score"]))
                    for t in target_tickers:
                        if t in csv_map:
                            results[t] = float(csv_map[t])
            except Exception as exc:
                logger.debug("Failed reading %s: %s", csv_path, exc)

    # 4. Neutral default
    for t in stock_tickers + bond_tickers:
        if t not in results:
            results[t] = 50.0

    return results


def build_investor_portfolio(
    risk_score: float,
    capital: float = 100_000.0,
    max_stocks: int = 10,
    use_sentiment: bool = True,
    fund_weight: float = 0.50,
    tech_weight: float = 0.50,
    equity_exposure: float = 1.00,
    reg: DataRegistry = default_registry,
) -> Dict:
    """Build a complete risk-matched portfolio (Equities + Bonds + Cash)."""
    if not reg.is_loaded:
        reg.load_all()

    fund_scores, tech_scores = load_model_predictions(reg)
    if not fund_scores and not tech_scores:
        return {"error": "No model predictions available"}

    sentiment_scores: Dict[str, float] = {}
    if use_sentiment:
        top_tickers = list(fund_scores.keys())[:50]
        sentiment_scores = load_sentiment_scores(top_tickers, base_path=reg.base_path)

    if use_sentiment and sentiment_scores:
        sent_w = 0.10
        eff_fund_w = fund_weight * (1.0 - sent_w)
        eff_tech_w = tech_weight * (1.0 - sent_w)
    else:
        sent_w = 0.0
        eff_fund_w = fund_weight
        eff_tech_w = tech_weight

    composite_df = compute_composite_scores(
        fund_scores,
        tech_scores,
        sentiment_scores=sentiment_scores if sentiment_scores else None,
        fund_weight=eff_fund_w,
        tech_weight=eff_tech_w,
        sentiment_weight=sent_w,
    )
    if composite_df is None or composite_df.empty:
        return {"error": "Failed to compute composite scores"}

    if reg.daily_prices.empty:
        return {"error": "No price data available"}

    stock_risk_df = reg.stock_risk_df
    if stock_risk_df.empty:
        stock_risk_df = compute_stock_risk_scores(
            reg.daily_prices, reg.spy_daily, reg.fund_df
        )

    bond_scores = load_bond_scores(reg.base_path)
    portfolio = build_portfolio_enhanced(
        composite_df=composite_df,
        stock_risk_df=stock_risk_df,
        investor_risk_score=risk_score,
        capital=capital,
        fundamental_df=reg.fund_df,
        daily_prices=reg.daily_prices,
        spy_daily=reg.spy_daily,
        max_stocks=max_stocks,
        bond_scores=bond_scores,
        equity_exposure=equity_exposure,
    )

    if "error" in portfolio:
        return portfolio

    all_allocations = portfolio["allocations"]
    stock_tickers = [a["ticker"] for a in all_allocations if a.get("type") == "Equity"]
    bond_tickers = [a["ticker"] for a in all_allocations if a.get("type") == "Bond"]
    sentiments = fetch_portfolio_sentiments(stock_tickers, bond_tickers, base_path=reg.base_path)

    for alloc in all_allocations:
        s_val = sentiments.get(alloc["ticker"], 50.0)
        alloc["sentiment_score"] = 50.0 if pd.isna(s_val) else float(s_val)

    portfolio["signal_weights"] = {
        "fundamental": round(eff_fund_w, 4),
        "technical": round(eff_tech_w, 4),
        "sentiment": round(sent_w, 4),
    }
    return portfolio


def get_current_regime(
    use_regime: bool = True,
    reg: DataRegistry = default_registry,
) -> Dict:
    """Detect live macro market regime from SPY price history."""
    if not reg.is_loaded:
        reg.load_all()

    if use_regime and not reg.spy_daily.empty:
        return detect_market_regime(reg.spy_daily)

    return {
        "regime": "Neutral",
        "fund_weight": 0.50,
        "tech_weight": 0.50,
        "equity_exposure": 1.00,
        "sma200_ratio": 1.0,
        "vol_63d": 0.15,
        "dd_126d": 0.0,
    }


def generate_portfolio_from_profile(
    profile_inputs: Dict,
    use_regime: bool = True,
    use_sentiment: bool = True,
    max_stocks: int = 10,
    reg: DataRegistry = default_registry,
) -> Dict:
    """End-to-end synchronous pipeline: SCF questionnaire -> Risk Score -> Regime -> Portfolio."""
    if not reg.is_loaded:
        reg.load_all()

    features = build_model_features(
        age=profile_inputs["age"],
        education=profile_inputs["education"],
        occupation=profile_inputs["occupation"],
        income_range=profile_inputs["income"],
        networth_range=profile_inputs["networth"],
        assets_range=profile_inputs["assets"],
        has_emergency=profile_inputs["has_emergency"],
        has_savings=profile_inputs["has_savings"],
        has_mutual=profile_inputs["has_mutual"],
        has_retirement=profile_inputs["has_retirement"],
    )

    risk_score = predict_risk_score(features, reg.risk_model, reg.risk_features or [])
    regime_info = get_current_regime(use_regime=use_regime, reg=reg)
    params = get_enhanced_params(risk_score)
    bucket_config = calculate_bucket_weights(risk_score)

    portfolio = build_investor_portfolio(
        risk_score=risk_score,
        capital=float(profile_inputs["capital"]),
        max_stocks=max_stocks,
        use_sentiment=use_sentiment,
        fund_weight=regime_info["fund_weight"],
        tech_weight=regime_info["tech_weight"],
        equity_exposure=regime_info["equity_exposure"],
        reg=reg,
    )

    if "error" in portfolio:
        return {"error": portfolio["error"]}

    return {
        "risk_score": risk_score,
        "risk_category": params.get("category", "Moderate"),
        "buckets": bucket_config.get("buckets", []),
        "bucket_weights": bucket_config.get("bucket_weights", []),
        "regime": regime_info,
        "portfolio": portfolio,
    }


def explain_holdings(
    tickers: List[str],
    top_k: int = 5,
    reg: DataRegistry = default_registry,
) -> Dict:
    """Compute per-stock Fundamental & Technical SHAP feature drivers."""
    if not reg.is_loaded:
        reg.load_all()

    if not tickers:
        return {}

    return explain_portfolio_stocks(
        tickers=[t.upper() for t in tickers],
        fund_model=reg.fund_model,
        fund_features=reg.fund_features,
        fund_df=reg.fund_df,
        tech_model=reg.tech_model,
        tech_features=reg.tech_features,
        tech_df=reg.tech_df,
        top_k=top_k,
    )