"""
Backtest Service — Historical portfolio vs S&P 500 backtest with disk-cached bond ETFs.

Zero Streamlit dependencies. Uses a two-tier (in-memory + local CSV) TTL cache
for bond ETF price histories so `yfinance` is queried at most once per ticker/day.
"""

import copy
import logging
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from services.data_registry import get_base_path

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

BOND_ETFS = [
    "SHY", "IEF", "AGG", "LQD", "HYG", "JNK", "EMB", "TLT",
    "BOND", "VCIT", "IGIB", "VCSH", "IGSB", "SCHO", "VGSH",
    "MBB", "TIP", "SCHP", "VTIP", "STIP", "GOVT", "BND",
    "PFF", "PFFD", "JEPI", "HYLB", "USHY", "ANGL", "HYDB",
    "FALN", "SJNK", "BWX", "FLRN", "FLOT", "IGOV", "VGIT",
    "SCHR", "VMBS", "NEAR", "SUB", "IUSB", "SPIB", "GBF",
    "USIG", "QLTA", "BNDX", "IAGG", "MUB", "SPSB", "VTEB",
    "LTPZ", "SPTL", "EDV", "ZROZ", "VGLT",
]

DEFAULT_COMMISSION_BPS = 5.0
DEFAULT_SLIPPAGE_BPS = 5.0
BOND_CACHE_TTL_SECONDS = 86_400  # 24 hours
BOND_CACHE_HISTORY_START = "2020-01-01"

_BOND_MEM_CACHE: Dict[str, tuple[float, pd.DataFrame]] = {}


def _get_bond_cache_dir() -> Path:
    cache_dir = get_base_path() / ".cache" / "bond_prices"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _normalize_date_series(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series)
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(None)
    return dt.dt.normalize()


def _load_single_bond_ticker(ticker: str, fetch_end: str) -> pd.DataFrame:
    """Fetch a single bond ETF from memory cache, disk cache, or yfinance."""
    now = time.time()
    ticker = ticker.upper()

    # 1. In-memory TTL cache
    if ticker in _BOND_MEM_CACHE:
        cached_ts, cached_df = _BOND_MEM_CACHE[ticker]
        if (now - cached_ts) < BOND_CACHE_TTL_SECONDS and not cached_df.empty:
            return cached_df

    # 2. Disk CSV TTL cache
    cache_file = _get_bond_cache_dir() / f"{ticker}.csv"
    if cache_file.exists():
        age = now - cache_file.stat().st_mtime
        if age < BOND_CACHE_TTL_SECONDS:
            try:
                disk_df = pd.read_csv(cache_file)
                if not disk_df.empty and {"date", "ticker", "adj_close"}.issubset(disk_df.columns):
                    disk_df["date"] = _normalize_date_series(disk_df["date"])
                    _BOND_MEM_CACHE[ticker] = (now, disk_df)
                    return disk_df
            except Exception as exc:
                logger.warning("Corrupt bond cache for %s (%s); refreshing.", ticker, exc)

    # 3. Network fetch from yfinance (full history since 2020 so any start_date hits cache)
    try:
        import yfinance as yf

        data = yf.Ticker(ticker).history(
            start=BOND_CACHE_HISTORY_START,
            end=fetch_end,
            auto_adjust=True,
        )
        if data.empty:
            return pd.DataFrame()

        price_col = "Adj Close" if "Adj Close" in data.columns else "Close"
        if price_col not in data.columns:
            return pd.DataFrame()

        rows = []
        for idx, row in data.iterrows():
            val = row[price_col]
            if pd.notna(val):
                ts = pd.Timestamp(idx)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert(None)
                rows.append({
                    "date": ts.normalize(),
                    "ticker": ticker,
                    "adj_close": float(val),
                })

        df = pd.DataFrame(rows)
        if not df.empty:
            df.to_csv(cache_file, index=False)
            _BOND_MEM_CACHE[ticker] = (now, df)
        return df

    except Exception as exc:
        logger.warning("yfinance fetch failed for bond %s: %s", ticker, exc)
        return pd.DataFrame()


def fetch_bond_prices(
    bond_tickers: List[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """Fetch split- and dividend-adjusted bond ETF prices using disk/memory TTL cache."""
    valid_tickers = [t.upper() for t in bond_tickers if t.upper() in BOND_ETFS]
    if not valid_tickers:
        return pd.DataFrame()

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    frames = []
    for ticker in valid_tickers:
        df = _load_single_bond_ticker(ticker, end_date)
        if not df.empty:
            sliced = df[(df["date"] >= start_ts) & (df["date"] < end_ts)]
            if not sliced.empty:
                frames.append(sliced)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def apply_equity_target(portfolio: Dict, target_pct: float) -> Dict:
    """Return a copy with the equity sleeve set to target_pct of capital.

    Raises equity by spending cash first, then bonds. Lowers equity by
    raising cash. Bonds are never increased by this helper.
    """

    def is_bond(alloc: Dict) -> bool:
        return alloc.get("type") == "Bond" or (
            alloc.get("type") is None and alloc.get("ticker") in BOND_ETFS
        )

    allocations = portfolio.get("allocations") or []
    current_equity = sum(
        float(a.get("weight_pct", 0.0) or 0.0) for a in allocations if not is_bond(a)
    )
    if current_equity <= 0:
        return portfolio

    current_bond = sum(
        float(a.get("weight_pct", 0.0) or 0.0) for a in allocations if is_bond(a)
    )
    target = float(np.clip(float(target_pct), 5.0, 95.0))
    new_bond = min(current_bond, 100.0 - target)
    new_cash = max(0.0, 100.0 - target - new_bond)

    out = copy.deepcopy(portfolio)
    for alloc in out.get("allocations", []):
        old_weight = float(alloc.get("weight_pct", 0.0) or 0.0)
        if is_bond(alloc):
            alloc["weight_pct"] = (
                round(old_weight * new_bond / current_bond, 2)
                if current_bond > 0
                else 0.0
            )
        else:
            alloc["weight_pct"] = round(old_weight * target / current_equity, 2)

    invested = sum(
        float(a.get("capital_allocated", 0.0) or 0.0) for a in out.get("allocations", [])
    )
    total_capital = invested + float(out.get("cash_amount", 0.0) or 0.0)
    if total_capital <= 0:
        total_capital = (
            float(out.get("equity_amount", 0.0) or 0.0)
            + float(out.get("bond_amount", 0.0) or 0.0)
            + float(out.get("cash_amount", 0.0) or 0.0)
        )

    for alloc in out.get("allocations", []):
        alloc["capital_allocated"] = round(
            total_capital * float(alloc["weight_pct"]) / 100.0, 2
        )

    out["equity_weight"] = round(target, 2)
    out["bond_weight"] = round(new_bond, 2)
    out["cash_weight"] = round(new_cash, 2)
    out["equity_amount"] = round(total_capital * target / 100.0, 2)
    out["bond_amount"] = round(total_capital * new_bond / 100.0, 2)
    out["cash_amount"] = round(total_capital * new_cash / 100.0, 2)
    return out


def calculate_real_backtest(
    portfolio: Dict,
    daily_prices: pd.DataFrame,
    spy_daily: pd.DataFrame,
    start_date: str = "2024-01-01",
    end_date: Optional[str] = None,
    commission_bps: float = DEFAULT_COMMISSION_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    cash_annual_rate: float = 0.04,
    use_dynamic_regime: bool = False,
    risk_off_exposure: float = 0.75,
    min_periods: int = 30,
) -> Dict:
    """
    Calculate historical performance of a portfolio vs S&P 500 across a common
    window for equities, bonds, and SPY while preserving the cash sleeve.
    """
    if not portfolio or "allocations" not in portfolio or not portfolio["allocations"]:
        return _empty_backtest_result(start_date)

    stock_allocations = []
    bond_allocations = []
    for alloc in portfolio["allocations"]:
        asset_type = alloc.get("type")
        if asset_type == "Bond" or (asset_type is None and alloc.get("ticker") in BOND_ETFS):
            bond_allocations.append(alloc)
        else:
            stock_allocations.append(alloc)

    stock_weight_map = {a["ticker"]: float(a["weight_pct"]) / 100.0 for a in stock_allocations}
    bond_weight_map = {a["ticker"]: float(a["weight_pct"]) / 100.0 for a in bond_allocations}

    stock_tickers = list(stock_weight_map.keys())
    bond_tickers = list(bond_weight_map.keys())

    target_stock_w = sum(stock_weight_map.values())
    target_bond_w = sum(bond_weight_map.values())

    if "cash_weight" in portfolio and portfolio["cash_weight"] is not None:
        cash_weight = float(portfolio["cash_weight"]) / 100.0
    else:
        cash_weight = max(0.0, 1.0 - target_stock_w - target_bond_w)
    cash_weight = float(np.clip(cash_weight, 0.0, 1.0))

    daily_prices = daily_prices.copy()
    spy_daily = spy_daily.copy()
    daily_prices["date"] = _normalize_date_series(daily_prices["date"])
    spy_daily["date"] = _normalize_date_series(spy_daily["date"])
    # Compute 200-day SMA on full SPY history before slicing (shifted 1 day = zero lookahead)
    spy_full_prices = spy_daily.groupby("date")["adj_close"].last().sort_index()
    spy_sma200 = spy_full_prices.rolling(window=200, min_periods=50).mean()
    historical_risk_off = (spy_full_prices < spy_sma200).shift(1).fillna(False)
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize() if end_date else None
    daily_prices = daily_prices[daily_prices["date"] >= start_ts]
    spy_daily = spy_daily[spy_daily["date"] >= start_ts]
    if end_ts is not None:
        daily_prices = daily_prices[daily_prices["date"] <= end_ts]
        spy_daily = spy_daily[spy_daily["date"] <= end_ts]

    if daily_prices.empty or spy_daily.empty:
        return _empty_backtest_result(start_date)

    stock_prices = daily_prices.pivot_table(
        index="date", columns="ticker", values="adj_close"
    ).sort_index()
    spy_prices = spy_daily.set_index("date")["adj_close"].sort_index()

    if stock_prices.empty or spy_prices.empty:
        return _empty_backtest_result(start_date)

    today_ts = pd.Timestamp.today().normalize()
    fetch_end_ts = min(stock_prices.index.max(), spy_prices.index.max(), today_ts)
    bond_fetch_end = (fetch_end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    bonds_included = False
    bond_prices = pd.DataFrame()

    if bond_tickers:
        bond_prices = fetch_bond_prices(bond_tickers, start_date, bond_fetch_end)
        if not bond_prices.empty:
            bond_prices["date"] = _normalize_date_series(bond_prices["date"])
            bond_prices = bond_prices[
                (bond_prices["date"] >= start_ts) & (bond_prices["date"] <= fetch_end_ts)
            ]
            bond_prices = bond_prices.pivot_table(
                index="date", columns="ticker", values="adj_close"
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
        cash_weight += target_bond_w

    cash_weight = float(np.clip(cash_weight, 0.0, 1.0))
    cash_daily_ret = (1.0 + cash_annual_rate) ** (1.0 / 252.0) - 1.0

    stock_contrib = (
        (stock_returns * stock_w).sum(axis=1)
        if not stock_returns.empty and len(stock_w) > 0
        else pd.Series(dtype=float)
    )
    bond_contrib = (
        (bond_returns * bond_w).sum(axis=1)
        if not bond_returns.empty and len(bond_w) > 0
        else pd.Series(dtype=float)
    )

    if not stock_contrib.empty and not bond_contrib.empty:
        sleeve_dates = stock_contrib.index.intersection(bond_contrib.index)
        stock_contrib = stock_contrib.loc[sleeve_dates]
        bond_contrib = bond_contrib.loc[sleeve_dates]
        invested_daily_return = stock_contrib + bond_contrib
    elif not stock_contrib.empty:
        invested_daily_return = stock_contrib
    else:
        invested_daily_return = bond_contrib

    regime_risk_off_pct = 0.0
    if use_dynamic_regime:
        risk_off_aligned = (
            historical_risk_off.reindex(invested_daily_return.index)
            .fillna(False)
            .astype(bool)
        )
        daily_exposure = np.where(risk_off_aligned.values, risk_off_exposure, 1.0)
        # Scale the whole portfolio, not just the risky sleeve, so the strategic
        # cash allocation is preserved instead of being levered back into risk.
        base_daily_return = invested_daily_return + (cash_weight * cash_daily_ret)
        port_daily_return = (
            base_daily_return * daily_exposure
            + (1.0 - daily_exposure) * cash_daily_ret
        )
        regime_risk_off_pct = float(risk_off_aligned.mean() * 100.0)
        avg_exposure = float(daily_exposure.mean())
        effective_cash_weight = float(
            1.0 - avg_exposure * (1.0 - cash_weight)
        )
    else:
        port_daily_return = invested_daily_return + (cash_weight * cash_daily_ret)
        effective_cash_weight = cash_weight
        avg_exposure = 1.0

    spy_returns = spy_prices.loc[:common_end_ts].pct_change(fill_method=None).dropna()
    common_dates = port_daily_return.index.intersection(spy_returns.index)

    if len(common_dates) < min_periods:
        return _empty_backtest_result(start_date)

    port_daily_return = port_daily_return.loc[common_dates]
    spy_returns = spy_returns.loc[common_dates]

    trading_days = 252
    risk_free_rate = 0.04

    one_way_cost = (commission_bps + slippage_bps) / 10000.0
    invested_weight = max(0.0, 1.0 - effective_cash_weight)
    initial_cost = one_way_cost * invested_weight

    annual_return_gross = port_daily_return.mean() * trading_days
    annual_vol = port_daily_return.std() * np.sqrt(trading_days)
    n_days = len(port_daily_return)
    cost_drag_annualised = initial_cost * (trading_days / max(n_days, 1))
    annual_return = annual_return_gross - cost_drag_annualised
    sharpe = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0.0

    spy_annual_return = spy_returns.mean() * trading_days
    spy_annual_vol = spy_returns.std() * np.sqrt(trading_days)
    spy_sharpe = (spy_annual_return - risk_free_rate) / spy_annual_vol if spy_annual_vol > 0 else 0.0

    covariance = np.cov(port_daily_return, spy_returns)[0, 1]
    spy_variance = np.var(spy_returns)
    beta = covariance / spy_variance if spy_variance > 0 else 1.0
    alpha = annual_return - (risk_free_rate + beta * (spy_annual_return - risk_free_rate))

    cumulative = (1 + port_daily_return).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    spy_cumulative = (1 + spy_returns).cumprod()
    spy_running_max = spy_cumulative.cummax()
    spy_drawdown = (spy_cumulative - spy_running_max) / spy_running_max
    spy_max_drawdown = spy_drawdown.min()
    # --- Matched Policy Benchmark (same average Equity / Bond / Cash exposures) ---
    stock_sum = float(stock_w.sum()) if len(stock_w) > 0 else 0.0
    bond_sum = float(bond_w.sum()) if len(bond_w) > 0 else 0.0

    bm_eq_w = stock_sum * avg_exposure
    bm_bond_w = bond_sum * avg_exposure
    bm_cash_w = cash_weight + (1.0 - avg_exposure) * (1.0 - cash_weight)

    bm_total_w = bm_eq_w + bm_bond_w + bm_cash_w
    if bm_total_w > 0:
        bm_eq_w, bm_bond_w, bm_cash_w = (
            bm_eq_w / bm_total_w,
            bm_bond_w / bm_total_w,
            bm_cash_w / bm_total_w,
        )

    agg_returns = pd.Series(cash_daily_ret, index=common_dates)
    if bm_bond_w > 0:
        agg_raw = fetch_bond_prices(["AGG"], start_date, bond_fetch_end)
        if not agg_raw.empty:
            agg_raw["date"] = _normalize_date_series(agg_raw["date"])
            agg_series = (
                agg_raw.groupby("date")["adj_close"].last().sort_index()
            )
            agg_pct = agg_series.pct_change(fill_method=None).reindex(common_dates)
            if agg_pct.notna().sum() >= 20:
                agg_returns = agg_pct.fillna(0.0)

    bm_daily_return = (
        bm_eq_w * spy_returns
        + bm_bond_w * agg_returns
        + bm_cash_w * cash_daily_ret
    )
    bm_annual_return = float(bm_daily_return.mean() * trading_days)
    bm_annual_vol = float(bm_daily_return.std() * np.sqrt(trading_days))
    bm_sharpe = (
        float((bm_annual_return - risk_free_rate) / bm_annual_vol)
        if bm_annual_vol > 0
        else 0.0
    )
    bm_cumulative = (1 + bm_daily_return).cumprod()
    bm_running_max = bm_cumulative.cummax()
    bm_drawdown = (bm_cumulative - bm_running_max) / bm_running_max
    bm_max_drawdown = float(bm_drawdown.min())

    eq_pct = int(round(bm_eq_w * 100))
    bd_pct = int(round(bm_bond_w * 100))
    cs_pct = max(0, 100 - eq_pct - bd_pct)
    bm_label = (
        f"{eq_pct}/{bd_pct} SPY/AGG"
        if cs_pct <= 2
        else f"{eq_pct}/{bd_pct}/{cs_pct} SPY/AGG/Cash"
    )
    beat_spy = annual_return > spy_annual_return
    outperformance = annual_return - spy_annual_return

    # --- Gross return attribution by sleeve ---
    exposure = pd.Series(1.0, index=common_dates)
    if use_dynamic_regime:
        exposure = (
            pd.Series(daily_exposure, index=invested_daily_return.index)
            .reindex(common_dates)
            .fillna(1.0)
        )
    stock_daily = (
        stock_contrib.reindex(common_dates).fillna(0.0)
        if not stock_contrib.empty
        else pd.Series(0.0, index=common_dates)
    )
    bond_daily = (
        bond_contrib.reindex(common_dates).fillna(0.0)
        if not bond_contrib.empty
        else pd.Series(0.0, index=common_dates)
    )
    equity_contribution_annual = float((stock_daily * exposure).mean() * trading_days)
    bond_contribution_annual = float((bond_daily * exposure).mean() * trading_days)
    cash_contribution_annual = float(
        (cash_weight * cash_daily_ret * exposure + (1.0 - exposure) * cash_daily_ret).mean()
        * trading_days
    )
    equity_sleeve_weight = float(bm_eq_w)
    bond_sleeve_weight = float(bm_bond_w)
    cash_sleeve_weight = float(bm_cash_w)
    equity_sleeve_return = (
        equity_contribution_annual / equity_sleeve_weight
        if equity_sleeve_weight > 0
        else 0.0
    )
    bond_sleeve_return = (
        bond_contribution_annual / bond_sleeve_weight
        if bond_sleeve_weight > 0
        else 0.0
    )
    cash_sleeve_return = (
        cash_contribution_annual / cash_sleeve_weight
        if cash_sleeve_weight > 0
        else 0.0
    )

    return {
        "annual_return": float(annual_return),
        "annual_return_gross": float(annual_return_gross),
        "cost_drag_annualised": float(cost_drag_annualised),
        "commission_bps": float(commission_bps),
        "slippage_bps": float(slippage_bps),
        "annual_volatility": float(annual_vol),
        "sharpe_ratio": float(sharpe),
        "alpha": float(alpha),
        "beta": float(beta),
        "max_drawdown": float(max_drawdown),
        "spy_annual_return": float(spy_annual_return),
        "spy_annual_volatility": float(spy_annual_vol),
        "spy_sharpe": float(spy_sharpe),
        "spy_max_drawdown": float(spy_max_drawdown),
        "cumulative_portfolio": cumulative,
        "cumulative_spy": spy_cumulative,
        "drawdown_series": drawdown,
        "spy_drawdown_series": spy_drawdown,
        "beat_spy": bool(beat_spy),
        "outperformance": float(outperformance),
        "start_date": start_date,
        "end_date": str(common_dates.max().date()),
        "n_periods": len(common_dates),
        "n_stocks": len(available_stock_tickers),
        "n_bonds": len(available_bond_tickers),
        "bonds_included": bonds_included,
        "cash_weight": float(effective_cash_weight * 100.0),
        "dynamic_regime_applied": bool(use_dynamic_regime),
        "regime_risk_off_pct": round(regime_risk_off_pct, 1),
        "benchmark_label": bm_label,
        "benchmark_annual_return": bm_annual_return,
        "benchmark_annual_volatility": bm_annual_vol,
        "benchmark_sharpe": bm_sharpe,
        "benchmark_max_drawdown": bm_max_drawdown,
        "beat_benchmark": bool(annual_return >= bm_annual_return),
        "benchmark_outperformance": float(annual_return - bm_annual_return),
        "benchmark_weights": {
            "equity": round(bm_eq_w, 4),
            "bond": round(bm_bond_w, 4),
            "cash": round(bm_cash_w, 4),
        },
        "equity_contribution_annual": equity_contribution_annual,
        "bond_contribution_annual": bond_contribution_annual,
        "cash_contribution_annual": cash_contribution_annual,
        "equity_sleeve_weight": equity_sleeve_weight,
        "bond_sleeve_weight": bond_sleeve_weight,
        "cash_sleeve_weight": cash_sleeve_weight,
        "equity_sleeve_return": equity_sleeve_return,
        "bond_sleeve_return": bond_sleeve_return,
        "cash_sleeve_return": cash_sleeve_return,
        "daily_returns": port_daily_return,
        "daily_benchmark_returns": bm_daily_return,
        "daily_spy_returns": spy_returns,
        "cumulative_benchmark": bm_cumulative,
        "benchmark_drawdown_series": bm_drawdown,
    }


def serialize_backtest_for_api(bt: Dict) -> Dict:
    """Convert pandas Series fields in a backtest dict into JSON-serializable lists."""
    cum_port = bt.get("cumulative_portfolio")
    cum_spy = bt.get("cumulative_spy")
    cum_bm = bt.get("cumulative_benchmark")
    dd_port = bt.get("drawdown_series")
    dd_spy = bt.get("spy_drawdown_series")
    dd_bm = bt.get("benchmark_drawdown_series")

    dates = (
        [str(d.date()) for d in cum_port.index]
        if isinstance(cum_port, pd.Series) and not cum_port.empty
        else []
    )
    portfolio_curve = [round(float(v), 6) for v in cum_port.values] if dates else []
    spy_curve = (
        [round(float(cum_spy.get(d, 1.0)), 6) for d in cum_port.index]
        if dates and isinstance(cum_spy, pd.Series)
        else []
    )
    bm_curve = (
        [round(float(cum_bm.get(d, 1.0)), 6) for d in cum_port.index]
        if dates and isinstance(cum_bm, pd.Series) and not cum_bm.empty
        else []
    )
    portfolio_drawdown = (
        [round(float(v), 6) for v in dd_port.values]
        if isinstance(dd_port, pd.Series) and not dd_port.empty
        else []
    )
    spy_drawdown = (
        [round(float(dd_spy.get(d, 0.0)), 6) for d in cum_port.index]
        if dates and isinstance(dd_spy, pd.Series)
        else []
    )
    bm_drawdown = (
        [round(float(dd_bm.get(d, 0.0)), 6) for d in cum_port.index]
        if dates and isinstance(dd_bm, pd.Series) and not dd_bm.empty
        else []
    )

    series_keys = {
        "cumulative_portfolio",
        "cumulative_spy",
        "cumulative_benchmark",
        "drawdown_series",
        "spy_drawdown_series",
        "benchmark_drawdown_series",
        "daily_returns",
        "daily_benchmark_returns",
        "daily_spy_returns",
    }
    scalar_payload = {k: v for k, v in bt.items() if k not in series_keys}
    scalar_payload["series"] = {
        "dates": dates,
        "portfolio": portfolio_curve,
        "spy": spy_curve,
        "benchmark": bm_curve,
        "portfolio_drawdown": portfolio_drawdown,
        "spy_drawdown": spy_drawdown,
        "benchmark_drawdown": bm_drawdown,
    }
    return scalar_payload


def _empty_backtest_result(start_date: str) -> Dict:
    return {
        "annual_return": 0.0,
        "annual_volatility": 0.0,
        "sharpe_ratio": 0.0,
        "alpha": 0.0,
        "beta": 1.0,
        "max_drawdown": 0.0,
        "spy_annual_return": 0.0,
        "spy_annual_volatility": 0.0,
        "spy_sharpe": 0.0,
        "spy_max_drawdown": 0.0,
        "cumulative_portfolio": pd.Series(dtype=float),
        "cumulative_spy": pd.Series(dtype=float),
        "drawdown_series": pd.Series(dtype=float),
        "spy_drawdown_series": pd.Series(dtype=float),
        "beat_spy": False,
        "outperformance": 0.0,
        "start_date": start_date,
        "end_date": "N/A",
        "n_periods": 0,
        "n_stocks": 0,
        "n_bonds": 0,
        "bonds_included": False,
    }