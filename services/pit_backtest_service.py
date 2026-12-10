"""
Point-in-Time Backtest Service — quarterly rebalanced historical simulation.

Rebuilds the portfolio at each quarter-end using only features, prices, and
regime data available on that date, then stitches the segment returns. Model
parameters are still trained through today; this removes "today's holdings
applied to the past", not the model's in-sample parameter bias.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from composite.portfolio_enhanced import build_portfolio_enhanced, load_bond_scores
from composite.regime import detect_market_regime
from composite.scorer import compute_composite_scores
from composite.stock_risk import compute_stock_risk_scores
from services.backtest_service import (
    _empty_backtest_result,
    apply_equity_target,
    calculate_real_backtest,
)
from services.data_registry import DataRegistry, predict_stock_scores, registry

logger = logging.getLogger(__name__)


def latest_as_of(df: pd.DataFrame, as_of_date: str, date_col: str) -> pd.DataFrame:
    """Latest row per ticker whose date column is on or before as_of_date."""
    if df.empty or date_col not in df.columns:
        return pd.DataFrame(columns=df.columns)

    dates = pd.to_datetime(df[date_col], errors="coerce")
    mask = dates.notna() & (dates <= pd.Timestamp(as_of_date))
    sliced = df.loc[mask].copy()
    sliced["_pit_date"] = dates[mask]
    sliced = sliced.sort_values(["ticker", "_pit_date"]).drop(columns="_pit_date")
    return sliced.groupby("ticker", as_index=False).tail(1).reset_index(drop=True)


def rebalance_dates(
    prices: pd.DataFrame,
    start_date: str,
    end_date: Optional[str] = None,
) -> List[pd.Timestamp]:
    """First trading day plus each quarter-end that falls strictly inside the window."""
    if prices.empty or "date" not in prices.columns:
        return []

    dates = pd.to_datetime(prices["date"]).dt.normalize().drop_duplicates().sort_values()
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize() if end_date else dates.max()
    dates = dates[(dates >= start) & (dates <= end)].reset_index(drop=True)
    if len(dates) < 2:
        return []

    quarter_ends = dates.groupby(dates.dt.to_period("Q")).max()
    out = [dates.iloc[0]]
    out.extend(d for d in quarter_ends if dates.iloc[0] < d < dates.iloc[-1])
    return list(dict.fromkeys(out))


def _empty_pit_result(
    start_date: str, rebalance_list: Optional[List[str]] = None
) -> Dict:
    out = _empty_backtest_result(start_date)
    out.update({
        "mode": "point_in_time",
        "rebalance_dates": rebalance_list or [],
        "n_rebalances": len(rebalance_list or []),
        "turnover": 0.0,
        "equity_target": None,
    })
    return out


def build_investor_portfolio_as_of(
    risk_score: float,
    as_of_date: str,
    capital: float,
    use_regime: bool,
    equity_target: Optional[float],
    reg: DataRegistry = registry,
) -> Dict:
    """Build the investor portfolio using only data available on as_of_date."""
    if not reg.is_loaded:
        reg.load_all()

    as_of_ts = pd.Timestamp(as_of_date).normalize()

    fund_date_col = next(
        (c for c in ("available_date", "filing_date", "quarter_end") if c in reg.fund_df.columns),
        None,
    )
    if not fund_date_col:
        return {"error": "No fundamental date column available"}
    fund_dates = pd.to_datetime(reg.fund_df[fund_date_col], errors="coerce")
    fund_hist = reg.fund_df.loc[fund_dates <= as_of_ts].copy()
    if fund_hist.empty:
        return {"error": f"No fundamental data as of {as_of_date}"}
    fund_latest = latest_as_of(fund_hist, as_of_date, fund_date_col)

    if "quarter_end" not in reg.tech_df.columns:
        return {"error": "No technical date column available"}
    tech_dates = pd.to_datetime(reg.tech_df["quarter_end"], errors="coerce")
    tech_hist = reg.tech_df.loc[tech_dates <= as_of_ts].copy()
    if tech_hist.empty:
        return {"error": f"No technical data as of {as_of_date}"}
    tech_latest = latest_as_of(tech_hist, as_of_date, "quarter_end")

    fund_scores = predict_stock_scores(fund_latest, reg.fund_model, reg.fund_features)
    tech_scores = predict_stock_scores(tech_latest, reg.tech_model, reg.tech_features)
    if not fund_scores and not tech_scores:
        return {"error": "No model predictions available"}

    prices = reg.daily_prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices[prices["date"] <= as_of_ts]
    spy = reg.spy_daily.copy()
    spy["date"] = pd.to_datetime(spy["date"])
    spy = spy[spy["date"] <= as_of_ts]
    if prices.empty or spy.empty:
        return {"error": f"No price data as of {as_of_date}"}

    if use_regime:
        regime = detect_market_regime(spy)
    else:
        regime = {
            "fund_weight": 0.5,
            "tech_weight": 0.5,
            "equity_exposure": 1.0,
        }

    composite = compute_composite_scores(
        fund_scores,
        tech_scores,
        sentiment_scores=None,
        fund_weight=float(regime["fund_weight"]),
        tech_weight=float(regime["tech_weight"]),
        sentiment_weight=0.0,
    )
    if composite is None or composite.empty:
        return {"error": "Failed to compute composite scores"}

    stock_risk = compute_stock_risk_scores(prices, spy, fund_hist)
    portfolio = build_portfolio_enhanced(
        composite_df=composite,
        stock_risk_df=stock_risk,
        investor_risk_score=risk_score,
        capital=capital,
        fundamental_df=fund_hist,
        daily_prices=prices,
        spy_daily=spy,
        max_stocks=10,
        as_of_date=str(as_of_ts.date()),
        bond_scores=load_bond_scores(reg.base_path),
        equity_exposure=float(regime["equity_exposure"]),
    )
    if "error" in portfolio:
        return portfolio
    if equity_target is not None:
        portfolio = apply_equity_target(portfolio, equity_target)
    return portfolio


def stitch_segments(
    segments: List[Dict],
    rebalance_list: List[str],
    turnover: float = 0.0,
) -> Dict:
    """Compound segment daily returns and recompute the full-period metrics."""
    valid = [
        s
        for s in segments
        if isinstance(s.get("daily_returns"), pd.Series) and not s["daily_returns"].empty
    ]
    if not valid:
        return _empty_pit_result(
            rebalance_list[0] if rebalance_list else "N/A", rebalance_list
        )

    def _concat(key: str) -> pd.Series:
        series = pd.concat(
            [s[key] for s in valid if isinstance(s.get(key), pd.Series)]
        ).sort_index()
        return series[~series.index.duplicated(keep="last")]

    port = _concat("daily_returns")
    bm = _concat("daily_benchmark_returns")
    spy = _concat("daily_spy_returns")
    common = port.index.intersection(bm.index).intersection(spy.index)
    port, bm, spy = port.loc[common], bm.loc[common], spy.loc[common]
    if port.empty:
        return _empty_pit_result(
            rebalance_list[0] if rebalance_list else "N/A", rebalance_list
        )

    trading_days = 252
    risk_free_rate = 0.04

    total_days = sum(
        int(s.get("n_periods", len(s["daily_returns"]))) for s in valid
    )
    total_days = max(total_days, 1)
    cost_drag = (
        sum(
            float(s.get("cost_drag_annualised", 0.0))
            * int(s.get("n_periods", len(s["daily_returns"])))
            for s in valid
        )
        / total_days
    )

    annual_return_gross = float(port.mean() * trading_days)
    annual_return = annual_return_gross - cost_drag
    annual_vol = float(port.std() * np.sqrt(trading_days))
    sharpe = (
        (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0.0
    )

    spy_annual_return = float(spy.mean() * trading_days)
    spy_annual_vol = float(spy.std() * np.sqrt(trading_days))
    spy_sharpe = (
        (spy_annual_return - risk_free_rate) / spy_annual_vol
        if spy_annual_vol > 0
        else 0.0
    )

    covariance = float(np.cov(port, spy)[0, 1])
    spy_variance = float(np.var(spy))
    beta = covariance / spy_variance if spy_variance > 0 else 1.0
    alpha = annual_return - (
        risk_free_rate + beta * (spy_annual_return - risk_free_rate)
    )

    cumulative = (1 + port).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max

    spy_cumulative = (1 + spy).cumprod()
    spy_running_max = spy_cumulative.cummax()
    spy_drawdown = (spy_cumulative - spy_running_max) / spy_running_max

    benchmark_weights = {"equity": 0.0, "bond": 0.0, "cash": 0.0}
    cash_weight = 0.0
    regime_risk_off_pct = 0.0
    for s in valid:
        n = int(s.get("n_periods", len(s["daily_returns"])))
        bw = s.get("benchmark_weights") or {}
        for key in benchmark_weights:
            benchmark_weights[key] += float(bw.get(key, 0.0)) * n
        cash_weight += float(s.get("cash_weight", 0.0)) * n
        regime_risk_off_pct += float(s.get("regime_risk_off_pct", 0.0)) * n

    for key in benchmark_weights:
        benchmark_weights[key] = round(benchmark_weights[key] / total_days, 4)
    cash_weight /= total_days
    regime_risk_off_pct /= total_days

    bm_annual_return = float(bm.mean() * trading_days)
    bm_annual_vol = float(bm.std() * np.sqrt(trading_days))
    bm_sharpe = (
        (bm_annual_return - risk_free_rate) / bm_annual_vol
        if bm_annual_vol > 0
        else 0.0
    )
    bm_cumulative = (1 + bm).cumprod()
    bm_running_max = bm_cumulative.cummax()
    bm_drawdown = (bm_cumulative - bm_running_max) / bm_running_max

    eq_pct = int(round(benchmark_weights["equity"] * 100))
    bd_pct = int(round(benchmark_weights["bond"] * 100))
    cs_pct = max(0, 100 - eq_pct - bd_pct)
    bm_label = (
        f"{eq_pct}/{bd_pct} SPY/AGG"
        if cs_pct <= 2
        else f"{eq_pct}/{bd_pct}/{cs_pct} SPY/AGG/Cash"
    )

    last = valid[-1]
    return {
        "annual_return": float(annual_return),
        "annual_return_gross": float(annual_return_gross),
        "cost_drag_annualised": float(cost_drag),
        "annual_volatility": float(annual_vol),
        "sharpe_ratio": float(sharpe),
        "alpha": float(alpha),
        "beta": float(beta),
        "max_drawdown": float(drawdown.min()),
        "spy_annual_return": float(spy_annual_return),
        "spy_annual_volatility": float(spy_annual_vol),
        "spy_sharpe": float(spy_sharpe),
        "spy_max_drawdown": float(spy_drawdown.min()),
        "cumulative_portfolio": cumulative,
        "cumulative_spy": spy_cumulative,
        "drawdown_series": drawdown,
        "spy_drawdown_series": spy_drawdown,
        "beat_spy": bool(annual_return > spy_annual_return),
        "outperformance": float(annual_return - spy_annual_return),
        "start_date": str(port.index.min().date()),
        "end_date": str(port.index.max().date()),
        "n_periods": len(port),
        "n_stocks": int(last.get("n_stocks", 0)),
        "n_bonds": int(last.get("n_bonds", 0)),
        "bonds_included": any(bool(s.get("bonds_included", False)) for s in valid),
        "cash_weight": float(cash_weight),
        "dynamic_regime_applied": any(
            bool(s.get("dynamic_regime_applied", False)) for s in valid
        ),
        "regime_risk_off_pct": float(regime_risk_off_pct),
        "benchmark_label": bm_label,
        "benchmark_annual_return": bm_annual_return,
        "benchmark_annual_volatility": bm_annual_vol,
        "benchmark_sharpe": bm_sharpe,
        "benchmark_max_drawdown": float(bm_drawdown.min()),
        "beat_benchmark": bool(annual_return >= bm_annual_return),
        "benchmark_outperformance": float(annual_return - bm_annual_return),
        "benchmark_weights": benchmark_weights,
        "equity_contribution_annual": 0.0,
        "bond_contribution_annual": 0.0,
        "cash_contribution_annual": 0.0,
        "cumulative_benchmark": bm_cumulative,
        "benchmark_drawdown_series": bm_drawdown,
        "daily_returns": port,
        "daily_benchmark_returns": bm,
        "daily_spy_returns": spy,
        "mode": "point_in_time",
        "rebalance_dates": rebalance_list,
        "n_rebalances": len(rebalance_list),
        "turnover": float(turnover),
    }


def run_point_in_time_backtest(
    risk_score: float,
    capital: float,
    start_date: str = "2024-01-01",
    end_date: Optional[str] = None,
    use_regime: bool = True,
    equity_target: Optional[float] = None,
    commission_bps: float = 5.0,
    slippage_bps: float = 5.0,
    reg: DataRegistry = registry,
) -> Dict:
    """Quarterly rebalanced backtest using as-of holdings at every rebalance."""
    if not reg.is_loaded:
        reg.load_all()

    rebalances = rebalance_dates(reg.daily_prices, start_date, end_date)
    if len(rebalances) < 2:
        return _empty_pit_result(start_date, [str(d.date()) for d in rebalances])

    price_dates = pd.to_datetime(reg.daily_prices["date"]).dt.normalize()
    last_date = price_dates.max()
    if end_date:
        last_date = min(last_date, pd.Timestamp(end_date).normalize())

    segments: List[Dict] = []
    rebalance_labels: List[str] = []
    previous_weights: Optional[Dict[str, float]] = None
    turnover = 0.0

    for i, rebal in enumerate(rebalances):
        seg_end = rebalances[i + 1] if i + 1 < len(rebalances) else last_date
        portfolio = build_investor_portfolio_as_of(
            risk_score=risk_score,
            as_of_date=str(rebal.date()),
            capital=capital,
            use_regime=use_regime,
            equity_target=equity_target,
            reg=reg,
        )
        if "error" in portfolio:
            logger.warning("PIT rebalance %s skipped: %s", rebal.date(), portfolio["error"])
            continue

        current_weights = {
            str(a["ticker"]): float(a.get("weight_pct", 0.0))
            for a in portfolio.get("allocations", [])
        }
        current_weights["CASH"] = float(portfolio.get("cash_weight", 0.0))
        if previous_weights is not None:
            keys = set(previous_weights) | set(current_weights)
            turnover += (
                sum(
                    abs(current_weights.get(k, 0.0) - previous_weights.get(k, 0.0))
                    for k in keys
                )
                / 2.0
            )
        previous_weights = current_weights

        segment = calculate_real_backtest(
            portfolio=portfolio,
            daily_prices=reg.daily_prices,
            spy_daily=reg.spy_daily,
            start_date=str(rebal.date()),
            end_date=str(pd.Timestamp(seg_end).date()),
            commission_bps=commission_bps,
            slippage_bps=slippage_bps,
            use_dynamic_regime=False,
            min_periods=2,
        )
        if segment.get("n_periods", 0) == 0:
            logger.warning("PIT segment starting %s produced no returns", rebal.date())
            continue

        segments.append(segment)
        rebalance_labels.append(str(rebal.date()))

    out = stitch_segments(segments, rebalance_labels, turnover=turnover / 100.0)
    out["dynamic_regime_applied"] = bool(use_regime)
    out["equity_target"] = equity_target
    return out
