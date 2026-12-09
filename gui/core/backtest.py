"""
Backtest Module - Real Backtest Calculation

Calculates real historical performance of a portfolio vs S&P 500 benchmark.
Uses actual historical data, preserves the cash sleeve, and aligns stock/bond
windows to a common end date.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List
import streamlit as st
import warnings

warnings.filterwarnings('ignore')

BOND_ETFS = [
    'SHY', 'IEF', 'AGG', 'LQD', 'HYG', 'JNK', 'EMB', 'TLT',
    'BOND', 'VCIT', 'IGIB', 'VCSH', 'IGSB', 'SCHO', 'VGSH',
    'MBB', 'TIP', 'SCHP', 'VTIP', 'STIP', 'GOVT', 'BND',
    'PFF', 'PFFD', 'JEPI', 'HYLB', 'USHY', 'ANGL', 'HYDB',
    'FALN', 'SJNK', 'BWX', 'FLRN', 'FLOT', 'IGOV', 'VGIT',
    'SCHR', 'VMBS', 'NEAR', 'SUB', 'IUSB', 'SPIB', 'GBF',
    'USIG', 'QLTA', 'BNDX', 'IAGG', 'MUB', 'SPSB', 'VTEB',
    'LTPZ', 'SPTL', 'EDV', 'ZROZ', 'VGLT'
]

DEFAULT_COMMISSION_BPS = 5.0
DEFAULT_SLIPPAGE_BPS = 5.0


def _normalize_date_series(series: pd.Series) -> pd.Series:
    """Convert a date series to tz-naive, midnight-normalized Timestamps."""
    dt = pd.to_datetime(series)
    if getattr(dt.dt, 'tz', None) is not None:
        dt = dt.dt.tz_convert(None)
    return dt.dt.normalize()


@st.cache_data(ttl=3600)
def fetch_bond_prices(_bond_tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch split- and dividend-adjusted bond ETF prices using yfinance.

    Parameters
    ----------
    _bond_tickers : List[str]
        List of bond ETF tickers (passed as argument to use in cache key)
    start_date : str
        Start date for price data (inclusive)
    end_date : str
        End date for price data (exclusive in yfinance)

    Returns
    -------
    pd.DataFrame
        DataFrame with columns [date, ticker, adj_close]
    """
    try:
        import yfinance as yf

        valid_tickers = [t for t in BOND_ETFS if t in _bond_tickers]
        if not valid_tickers:
            return pd.DataFrame()

        result_rows = []
        for ticker in valid_tickers:
            try:
                ticker_obj = yf.Ticker(ticker)
                data = ticker_obj.history(
                    start=start_date,
                    end=end_date,
                    auto_adjust=True,
                )

                if data.empty:
                    continue

                price_col = 'Adj Close' if 'Adj Close' in data.columns else 'Close'
                if price_col not in data.columns:
                    continue

                for idx, row in data.iterrows():
                    val = row[price_col]
                    if pd.notna(val):
                        ts = pd.Timestamp(idx)
                        if ts.tzinfo is not None:
                            ts = ts.tz_convert(None)
                        norm_date = ts.normalize()
                        result_rows.append({
                            'date': norm_date,
                            'ticker': ticker,
                            'adj_close': float(val),
                        })
            except Exception:
                continue

        return pd.DataFrame(result_rows)

    except Exception:
        return pd.DataFrame()


def calculate_real_backtest(
    portfolio: Dict,
    daily_prices: pd.DataFrame,
    spy_daily: pd.DataFrame,
    start_date: str = '2024-01-01',
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    cash_annual_rate: float = 0.04,
) -> Dict:
    """
    Calculate real backtest using historical price data across a common window
    for equities, bonds, and SPY while preserving the portfolio's cash sleeve.
    """
    if not portfolio or 'allocations' not in portfolio or not portfolio['allocations']:
        return _empty_backtest_result(start_date)

    # Separate stocks and bonds while preserving original portfolio weights
    stock_allocations = []
    bond_allocations = []
    for alloc in portfolio['allocations']:
        asset_type = alloc.get('type')
        if asset_type == 'Bond' or (asset_type is None and alloc.get('ticker') in BOND_ETFS):
            bond_allocations.append(alloc)
        else:
            stock_allocations.append(alloc)

    stock_weight_map = {a['ticker']: float(a['weight_pct']) / 100.0 for a in stock_allocations}
    bond_weight_map = {a['ticker']: float(a['weight_pct']) / 100.0 for a in bond_allocations}

    stock_tickers = list(stock_weight_map.keys())
    bond_tickers = list(bond_weight_map.keys())

    target_stock_w = sum(stock_weight_map.values())
    target_bond_w = sum(bond_weight_map.values())

    if 'cash_weight' in portfolio and portfolio['cash_weight'] is not None:
        cash_weight = float(portfolio['cash_weight']) / 100.0
    else:
        cash_weight = max(0.0, 1.0 - target_stock_w - target_bond_w)
    cash_weight = float(np.clip(cash_weight, 0.0, 1.0))

    # Normalize dates and filter to start_date
    daily_prices = daily_prices.copy()
    spy_daily = spy_daily.copy()
    daily_prices['date'] = _normalize_date_series(daily_prices['date'])
    spy_daily['date'] = _normalize_date_series(spy_daily['date'])

    start_ts = pd.Timestamp(start_date).normalize()
    daily_prices = daily_prices[daily_prices['date'] >= start_ts]
    spy_daily = spy_daily[spy_daily['date'] >= start_ts]

    if daily_prices.empty or spy_daily.empty:
        return _empty_backtest_result(start_date)

    stock_prices = daily_prices.pivot_table(
        index='date',
        columns='ticker',
        values='adj_close',
    ).sort_index()

    spy_prices = spy_daily.set_index('date')['adj_close'].sort_index()
    if stock_prices.empty or spy_prices.empty:
        return _empty_backtest_result(start_date)

    # Determine common end date across stocks, SPY, and today (no 400-day cap)
    today_ts = pd.Timestamp.today().normalize()
    fetch_end_ts = min(stock_prices.index.max(), spy_prices.index.max(), today_ts)
    bond_fetch_end = (fetch_end_ts + pd.Timedelta(days=1)).strftime('%Y-%m-%d')

    # Fetch bond prices through the full common end date
    bonds_included = False
    bond_prices = pd.DataFrame()

    if bond_tickers:
        bond_prices = fetch_bond_prices(bond_tickers, start_date, bond_fetch_end)
        if not bond_prices.empty:
            bond_prices['date'] = _normalize_date_series(bond_prices['date'])
            bond_prices = bond_prices[
                (bond_prices['date'] >= start_ts) & (bond_prices['date'] <= fetch_end_ts)
            ]
            bond_prices = bond_prices.pivot_table(
                index='date',
                columns='ticker',
                values='adj_close',
            ).sort_index()
            if not bond_prices.empty:
                bonds_included = True

    common_end_ts = (
        min(fetch_end_ts, bond_prices.index.max())
        if (bonds_included and not bond_prices.empty)
        else fetch_end_ts
    )

    available_stock_tickers = [t for t in stock_tickers if t in stock_prices.columns]
    available_bond_tickers = (
        [t for t in bond_tickers if t in bond_prices.columns]
        if (bonds_included and not bond_prices.empty)
        else []
    )

    if len(available_stock_tickers) + len(available_bond_tickers) < 2:
        return _empty_backtest_result(start_date)

    # Re-scale available tickers within each sleeve so missing tickers don't distort sleeve weights
    if available_stock_tickers and target_stock_w > 0:
        raw_sw = np.array([stock_weight_map[t] for t in available_stock_tickers], dtype=float)
        stock_w = (raw_sw / raw_sw.sum()) * target_stock_w if raw_sw.sum() > 0 else raw_sw
        stock_returns = (
            stock_prices.loc[:common_end_ts, available_stock_tickers]
            .pct_change(fill_method=None)
            .iloc[1:]
            .fillna(0.0)
        )
    else:
        stock_w = np.array([], dtype=float)
        stock_returns = pd.DataFrame()
        cash_weight += target_stock_w

    if available_bond_tickers and target_bond_w > 0:
        raw_bw = np.array([bond_weight_map[t] for t in available_bond_tickers], dtype=float)
        bond_w = (raw_bw / raw_bw.sum()) * target_bond_w if raw_bw.sum() > 0 else raw_bw
        bond_returns = (
            bond_prices.loc[:common_end_ts, available_bond_tickers]
            .pct_change(fill_method=None)
            .iloc[1:]
            .fillna(0.0)
        )
    else:
        bond_w = np.array([], dtype=float)
        bond_returns = pd.DataFrame()
        # Park uninvested bond sleeve in cash rather than inflating equity weight
        cash_weight += target_bond_w

    cash_weight = float(np.clip(cash_weight, 0.0, 1.0))
    cash_daily_ret = (1.0 + cash_annual_rate) ** (1.0 / 252.0) - 1.0

    # Combine equity sleeve, bond sleeve, and cash sleeve on common trading dates
    if not stock_returns.empty and not bond_returns.empty:
        sleeve_dates = stock_returns.index.intersection(bond_returns.index)
        stock_contrib = (stock_returns.loc[sleeve_dates] * stock_w).sum(axis=1)
        bond_contrib = (bond_returns.loc[sleeve_dates] * bond_w).sum(axis=1)
        port_daily_return = stock_contrib + bond_contrib + (cash_weight * cash_daily_ret)
    elif not stock_returns.empty:
        port_daily_return = (stock_returns * stock_w).sum(axis=1) + (cash_weight * cash_daily_ret)
    else:
        port_daily_return = (bond_returns * bond_w).sum(axis=1) + (cash_weight * cash_daily_ret)

    # Calculate SPY returns over the exact same window
    spy_returns = spy_prices.loc[:common_end_ts].pct_change(fill_method=None).dropna()
    common_dates = port_daily_return.index.intersection(spy_returns.index)

    if len(common_dates) < 30:
        return _empty_backtest_result(start_date)

    port_daily_return = port_daily_return.loc[common_dates]
    spy_returns = spy_returns.loc[common_dates]

    # Calculate metrics
    trading_days = 252
    risk_free_rate = 0.04

    # Day-0 entry transaction cost applies only to the invested portion (1 - cash)
    one_way_cost = (commission_bps + slippage_bps) / 10000.0
    invested_weight = max(0.0, 1.0 - cash_weight)
    initial_cost = one_way_cost * invested_weight

    annual_return_gross = port_daily_return.mean() * trading_days
    annual_vol = port_daily_return.std() * np.sqrt(trading_days)
    n_days = len(port_daily_return)
    cost_drag_annualised = initial_cost * (trading_days / max(n_days, 1))
    annual_return = annual_return_gross - cost_drag_annualised
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0.0

    # SPY metrics
    spy_annual_return = spy_returns.mean() * trading_days
    spy_annual_vol = spy_returns.std() * np.sqrt(trading_days)
    spy_sharpe = (spy_annual_return - risk_free_rate) / spy_annual_vol if spy_annual_vol > 0 else 0.0

    # Beta & Alpha (using net return)
    covariance = np.cov(port_daily_return, spy_returns)[0, 1]
    spy_variance = np.var(spy_returns)
    beta = covariance / spy_variance if spy_variance > 0 else 1.0
    alpha = annual_return - (risk_free_rate + beta * (spy_annual_return - risk_free_rate))

    # Max Drawdown
    cumulative = (1 + port_daily_return).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    # SPY cumulative for charting
    spy_cumulative = (1 + spy_returns).cumprod()
    # SPY cumulative & max drawdown
    spy_cumulative = (1 + spy_returns).cumprod()
    spy_running_max = spy_cumulative.cummax()
    spy_drawdown = (spy_cumulative - spy_running_max) / spy_running_max
    spy_max_drawdown = spy_drawdown.min()

    beat_spy = annual_return > spy_annual_return
    outperformance = annual_return - spy_annual_return

    return {
        'annual_return': float(annual_return),
        'annual_return_gross': float(annual_return_gross),
        'cost_drag_annualised': float(cost_drag_annualised),
        'commission_bps': float(commission_bps),
        'slippage_bps': float(slippage_bps),
        'cash_weight': float(cash_weight * 100.0),
        'annual_volatility': float(annual_vol),
        'sharpe_ratio': float(sharpe),
        'alpha': float(alpha),
        'beta': float(beta),
        'max_drawdown': float(max_drawdown),
        'spy_annual_return': float(spy_annual_return),
        'spy_sharpe': float(spy_sharpe),
        'cumulative_portfolio': cumulative,
        'cumulative_spy': spy_cumulative,
        'beat_spy': bool(beat_spy),
        'outperformance': float(outperformance),
        'start_date': start_date,
        'end_date': str(common_dates.max().date()),
        'n_periods': len(common_dates),
        'n_stocks': len(available_stock_tickers),
        'n_bonds': len(available_bond_tickers),
        'bonds_included': bonds_included,
        'spy_annual_volatility': float(spy_annual_vol),
        'spy_max_drawdown': float(spy_max_drawdown),
    }


def _empty_backtest_result(start_date: str) -> Dict:
    """Return an empty backtest result when data is unavailable."""
    return {
        'annual_return': 0.0,
        'annual_volatility': 0.0,
        'sharpe_ratio': 0.0,
        'alpha': 0.0,
        'beta': 1.0,
        'max_drawdown': 0.0,
        'spy_annual_return': 0.0,
        'spy_sharpe': 0.0,
        'cumulative_portfolio': pd.Series(),
        'cumulative_spy': pd.Series(),
        'beat_spy': False,
        'outperformance': 0.0,
        'start_date': start_date,
        'end_date': 'N/A',
        'n_periods': 0,
        'n_stocks': 0,
        'n_bonds': 0,
        'bonds_included': False,
        'spy_annual_volatility': 0.0,
        'spy_max_drawdown': 0.0,
    }


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format a decimal as percentage string."""
    sign = '+' if value >= 0 else ''
    return f"{sign}{value * 100:.{decimals}f}%"


def format_ratio(value: float, decimals: int = 2) -> str:
    """Format a ratio with specified decimals."""
    return f"{value:.{decimals}f}"