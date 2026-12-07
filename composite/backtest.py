"""
Long-Only Backtesting for Risk Buckets.

For each risk bucket (1-5), simulates quarterly rebalancing over historical
periods and tracks portfolio performance metrics.

Costs applied to every rebalance:
  - Commission: 5 bps per side (DEFAULT_COMMISSION_BPS)
  - Slippage:   5 bps per side (DEFAULT_SLIPPAGE_BPS)
Total round-trip cost per turnover unit = 2 * (commission + slippage)
                                        = 2 * 10bps = 20bps.
The per-quarter cost charged to the portfolio is:
    cost = turnover * one_way_cost
where turnover is the L1 distance between successive weight vectors and
one_way_cost = (commission_bps + slippage_bps) / 10000.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


DEFAULT_COMMISSION_BPS = 5.0  # per side
DEFAULT_SLIPPAGE_BPS   = 5.0  # per side


def _compute_turnover(prev_weights: Optional[np.ndarray],
                      prev_tickers: Optional[List[str]],
                      new_weights: np.ndarray,
                      new_tickers: List[str]) -> float:
    """L1 turnover between two weight vectors aligned on a ticker union."""
    if prev_weights is None or prev_tickers is None:
        # First period: full purchase, turnover = sum(new_weights) = 1.0
        return float(np.sum(np.abs(new_weights)))
    universe = list(dict.fromkeys(prev_tickers + new_tickers))
    prev_aligned = np.array([
        prev_weights[prev_tickers.index(t)] if t in prev_tickers else 0.0
        for t in universe
    ])
    new_aligned = np.array([
        new_weights[new_tickers.index(t)] if t in new_tickers else 0.0
        for t in universe
    ])
    return float(np.sum(np.abs(new_aligned - prev_aligned)))


def backtest_bucket(
    composite_scores_history: List[pd.DataFrame],
    stock_risk_df: pd.DataFrame,
    returns_history: pd.DataFrame,
    bucket: int,
    top_n: int = 10,
    gamma: float = 2.0,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> Dict:
    """
    Backtest a single risk bucket with quarterly rebalancing.

    Parameters
    ----------
    composite_scores_history : List[pd.DataFrame]
        List of composite score DataFrames, one per quarter.
        Each has columns: ticker, composite_score
    stock_risk_df : pd.DataFrame
        Stock risk scores with columns: ticker, risk_bucket
    returns_history : pd.DataFrame
        Historical quarterly returns with columns: ticker, quarter_end,
        and fwd_return_1q (or quarterly_return)
    bucket : int
        Risk bucket to backtest (1-5)
    top_n : int
        Number of top stocks to select per quarter
    gamma : float
        Exponential weighting exponent

    Returns
    -------
    dict
        Backtest results with returns, Sharpe, max DD, hit rate
    """
    eligible_tickers = stock_risk_df[stock_risk_df['risk_bucket'] == bucket]['ticker'].tolist()

    if not eligible_tickers:
        return {'error': f'No stocks in bucket {bucket}'}

    one_way_cost = (commission_bps + slippage_bps) / 10000.0  # e.g., 10bps = 0.001

    quarterly_returns_gross = []
    quarterly_returns_net   = []
    quarterly_turnover      = []
    quarterly_costs         = []
    hit_count = 0
    total_periods = 0

    prev_weights: Optional[np.ndarray] = None
    prev_tickers: Optional[List[str]]  = None

    ret_col = (
        'fwd_return_1q'
        if 'fwd_return_1q' in returns_history.columns
        else 'quarterly_return'
    )
    returns_by_quarter = None
    if 'ticker' in returns_history.columns:
        if 'quarter_end' in returns_history.columns:
            returns_by_quarter = [
                quarter for _, quarter in returns_history.groupby('quarter_end', sort=True)
            ]
        else:
            returns_by_quarter = [returns_history]

    for i, scores_df in enumerate(composite_scores_history):
        # Filter to eligible stocks in this bucket
        eligible = scores_df[scores_df['ticker'].isin(eligible_tickers)].copy()
        if len(eligible) < 3:
            continue

        # Select top N by composite score
        selected = eligible.sort_values('composite_score', ascending=False).head(top_n)

        # Exponential weighting
        scores = selected['composite_score'].values
        raw_w = np.power(scores, gamma)
        weights = raw_w / raw_w.sum()

        new_tickers = selected['ticker'].tolist()

        # Turnover cost: applied at the start of this period (rebalance), before
        # the period's gross return accrues.
        turnover = _compute_turnover(prev_weights, prev_tickers, weights, new_tickers)
        period_cost = turnover * one_way_cost

        # Get actual returns for this quarter
        if returns_by_quarter is not None:
            if i >= len(returns_by_quarter):
                continue
            quarter_returns = returns_by_quarter[i]
            stock_rets = quarter_returns.set_index('ticker')[ret_col]
        elif i < len(returns_history):
            quarter_returns = returns_history.iloc[i]
            stock_rets = quarter_returns
        else:
            continue

        # Compute portfolio return
        port_ret = 0.0
        for j, (_, row) in enumerate(selected.iterrows()):
            ticker = row['ticker']
            if ticker in stock_rets.index:
                ret = stock_rets[ticker]
                if not np.isnan(ret):
                    port_ret += weights[j] * ret
                    total_periods += 1
                    if ret > 0:
                        hit_count += 1

        quarterly_returns_gross.append(port_ret)
        quarterly_returns_net.append(port_ret - period_cost)
        quarterly_turnover.append(turnover)
        quarterly_costs.append(period_cost)

        prev_weights = weights
        prev_tickers = new_tickers

    if not quarterly_returns_net:
        return {'error': f'No return data for bucket {bucket}'}

    rets_gross = np.array(quarterly_returns_gross)
    rets_net   = np.array(quarterly_returns_net)

    cumulative = np.cumprod(1 + rets_net)
    n_quarters = len(rets_net)
    ann_return_net = float(cumulative[-1] ** (4.0 / n_quarters) - 1.0)
    ann_return_gross = float(np.prod(1 + rets_gross) ** (4.0 / n_quarters) - 1.0)
    ann_vol = float(np.std(rets_net, ddof=1) * np.sqrt(4)) if n_quarters > 1 else 0.0
    sharpe_net = (ann_return_net - 0.04) / (ann_vol + 1e-10)

    running_max  = np.maximum.accumulate(cumulative)
    drawdowns    = (cumulative - running_max) / running_max
    max_dd       = np.min(drawdowns)

    hit_rate = hit_count / max(total_periods, 1)

    avg_turnover_per_q = float(np.mean(quarterly_turnover)) if quarterly_turnover else 0.0
    total_cost_drag    = float(np.sum(quarterly_costs))

    return {
        'bucket': bucket,
        'n_periods': len(quarterly_returns_net),
        # Net is the headline number; gross kept for diagnostics.
        'annualized_return': round(float(ann_return_net), 4),
        'annualized_return_gross': round(float(ann_return_gross), 4),
        'annualized_volatility': round(float(ann_vol), 4),
        'sharpe_ratio': round(float(sharpe_net), 4),
        'max_drawdown': round(float(max_dd), 4),
        'hit_rate': round(float(hit_rate), 4),
        'avg_turnover_per_quarter': round(avg_turnover_per_q, 4),
        'total_cost_drag': round(total_cost_drag, 4),
        'commission_bps': commission_bps,
        'slippage_bps': slippage_bps,
        'quarterly_returns': [round(float(r), 4) for r in quarterly_returns_net],
        'quarterly_returns_gross': [round(float(r), 4) for r in quarterly_returns_gross],
    }


def backtest_all_buckets(
    composite_scores_history: List[pd.DataFrame],
    stock_risk_df: pd.DataFrame,
    returns_history: pd.DataFrame,
    top_n: int = 10,
    gamma: float = 2.0,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> Dict[int, Dict]:
    """Backtest all 5 risk buckets. Returns {bucket_id: results}."""
    results = {}
    for bucket in range(1, 6):
        print(f"\n  Backtesting Bucket {bucket}...")
        result = backtest_bucket(
            composite_scores_history, stock_risk_df, returns_history,
            bucket=bucket, top_n=top_n, gamma=gamma,
            commission_bps=commission_bps, slippage_bps=slippage_bps,
        )
        results[bucket] = result
        if 'error' not in result:
            print(f"    Ann Return: {result['annualized_return']:+.2%}  "
                  f"Vol: {result['annualized_volatility']:.2%}  "
                  f"Sharpe: {result['sharpe_ratio']:.2f}  "
                  f"Max DD: {result['max_drawdown']:.2%}  "
                  f"Hit Rate: {result['hit_rate']:.0%}")
        else:
            print(f"    Error: {result['error']}")

    return results


def print_backtest_summary(results: Dict[int, Dict]):
    """Print formatted backtest summary table."""
    print("\n" + "=" * 80)
    print(" BACKTEST SUMMARY (Long-Only, Quarterly Rebalance, 1-Year Horizon)")
    print("=" * 80)
    print(f"\n  {'Bucket':>8} {'Ann Return':>12} {'Volatility':>12} {'Sharpe':>8} {'Max DD':>10} {'Hit Rate':>10} {'Periods':>8}")
    print("  " + "-" * 72)

    bucket_names = {
        1: '1 (Safest)',
        2: '2',
        3: '3',
        4: '4',
        5: '5 (Riskiest)',
    }

    for b in range(1, 6):
        r = results.get(b, {})
        if 'error' in r:
            print(f"  {bucket_names[b]:>8} {'N/A':>12} {'N/A':>12} {'N/A':>8} {'N/A':>10} {'N/A':>10} {'N/A':>8}")
        else:
            print(f"  {bucket_names[b]:>8} {r['annualized_return']:>+11.2%} "
                  f"{r['annualized_volatility']:>11.2%} {r['sharpe_ratio']:>8.2f} "
                  f"{r['max_drawdown']:>10.2%} {r['hit_rate']:>10.0%} "
                  f"{r['n_periods']:>8}")

    print("\n" + "=" * 80)
