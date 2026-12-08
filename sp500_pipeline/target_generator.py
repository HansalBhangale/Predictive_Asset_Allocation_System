"""
Target Variable Generator
===========================
Generates forward-looking labels for ML model training:
  - Forward 1-year return
  - Forward 3-year return
  - Excess return vs S&P 500 benchmark (SPY)
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_pit_value_ratios(
    df: pd.DataFrame,
    splits_by_ticker: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Compute leak-free point-in-time valuation yields safely (NaN if inputs missing).

    Uses raw split-adjusted Close (`entry_price_raw`) for market cap and
    split+dividend-adjusted `entry_price` only for return targets.
    """
    df = df.sort_values(["ticker", "quarter_end"]).copy()
    yield_cols = ["earnings_yield", "book_to_market", "fcf_yield", "sales_to_price"]

    price_col = "entry_price_raw" if "entry_price_raw" in df.columns else "entry_price"
    if df.empty or price_col not in df.columns:
        df["market_cap_pit"] = np.nan
        for c in yield_cols:
            df[c] = np.nan
        return df

    # 1. Trailing 4-quarter (TTM) sums strictly backward-looking per ticker
    for col in ["net_income", "free_cash_flow", "operating_cash_flow", "revenue"]:
        if col in df.columns:
            df[f"{col}_ttm"] = (
                df.groupby("ticker")[col]
                .transform(lambda s: s.rolling(4, min_periods=4).sum())
            )
        else:
            df[f"{col}_ttm"] = np.nan

    # 2. Split-adjust historical XBRL shares to match split-adjusted raw entry price
    shares_col = next(
        (c for c in ["shares_outstanding", "weighted_avg_shares_diluted"] if c in df.columns),
        None,
    )
    if shares_col is None:
        df["market_cap_pit"] = np.nan
        for c in yield_cols:
            df[c] = np.nan
        return df

    adj_shares = pd.to_numeric(df[shares_col], errors="coerce").copy()
    q_end_dt = pd.to_datetime(df["quarter_end"], errors="coerce").dt.tz_localize(None)

    if splits_by_ticker:
        for ticker, idx in df.groupby("ticker").groups.items():
            splits = splits_by_ticker.get(ticker)
            if splits is None or splits.empty:
                continue
            q_dates = q_end_dt.loc[idx]
            mult = q_dates.apply(
                lambda d: splits[splits.index > d].prod() if pd.notna(d) and (splits.index > d).any() else 1.0
            )
            adj_shares.loc[idx] = adj_shares.loc[idx] * mult.values

    # 3. Point-in-time Market Cap at available_date (raw Close, not dividend-adjusted)
    entry_price = pd.to_numeric(df[price_col], errors="coerce")
    df["market_cap_pit"] = entry_price * adj_shares
    valid_mcap = df["market_cap_pit"].where(df["market_cap_pit"] > 1e7)

    # 4. Point-in-time Value Yields
    equity = pd.to_numeric(df["stockholders_equity"], errors="coerce") if "stockholders_equity" in df.columns else np.nan
    df["earnings_yield"] = (df["net_income_ttm"] / valid_mcap).clip(-0.5, 0.5)
    df["book_to_market"] = (equity / valid_mcap).clip(-0.5, 5.0)
    df["fcf_yield"] = (df["free_cash_flow_ttm"] / valid_mcap).clip(-0.5, 0.5)
    df["sales_to_price"] = (df["revenue_ttm"] / valid_mcap).clip(0.0, 10.0)

    return df


MAX_FILING_LAG_DAYS = 90
PRICE_MATCH_TOLERANCE = pd.Timedelta(days=7)


def compute_targets(
    df: pd.DataFrame,
    daily_prices_df: pd.DataFrame,
    spy_daily_df: pd.DataFrame,
    splits_by_ticker: dict[str, pd.Series] | None = None,
) -> pd.DataFrame:
    """Compute point-in-time features and quarter-end-anchored forward returns.

    Labels run from the fiscal quarter end to +1Y/+3Y, so every row has one
    uniform forward window. Anchoring to filing dates instead gives quarters of
    the same ticker the same window and lets very late filings produce labels
    whose entry/exit dates are far outside the feature period.

    Rows whose filing arrived more than MAX_FILING_LAG_DAYS after quarter end,
    and rows dated before the ticker's first traded price, are dropped.
    """
    result = df.copy()
    result["quarter_end"] = (
        pd.to_datetime(result["quarter_end"]).dt.normalize().astype("datetime64[ns]")
    )

    if "filing_date" in result.columns:
        result["available_date"] = pd.to_datetime(result["filing_date"]).dt.normalize()
        result["available_date"] = result["available_date"].fillna(
            result["quarter_end"] + pd.Timedelta(days=60)
        )
    else:
        result["available_date"] = result["quarter_end"] + pd.Timedelta(days=60)

    result["target_date_1y"] = result["quarter_end"] + pd.Timedelta(days=365)
    result["target_date_3y"] = result["quarter_end"] + pd.Timedelta(days=1095)

    result["available_date"] = result["available_date"].astype("datetime64[ns]")
    result["target_date_1y"] = result["target_date_1y"].astype("datetime64[ns]")
    result["target_date_3y"] = result["target_date_3y"].astype("datetime64[ns]")

    daily = daily_prices_df[["ticker", "date"]].copy()
    raw_close = (
        daily_prices_df["Close"] if "Close" in daily_prices_df.columns
        else pd.Series(np.nan, index=daily.index)
    )
    adj_close = (
        daily_prices_df["Adj Close"] if "Adj Close" in daily_prices_df.columns
        else raw_close
    )
    daily["entry_price_raw"] = pd.to_numeric(raw_close, errors="coerce")
    daily["entry_price"] = pd.to_numeric(adj_close, errors="coerce")
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize().astype("datetime64[ns]")

    parts = []
    for ticker, g in result.groupby("ticker"):
        px = daily[daily["ticker"] == ticker].sort_values("date")
        if px.empty:
            g = g.sort_values("available_date").copy()
            g["entry_price"] = np.nan
            g["entry_price_raw"] = np.nan
            g["fwd_return_1y"] = np.nan
            g["fwd_return_3y"] = np.nan
            parts.append(g)
            continue

        # Valuation price at filing date (point-in-time features)
        g = pd.merge_asof(
            g.sort_values("available_date"),
            px[["date", "entry_price_raw", "entry_price"]],
            left_on="available_date", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        # Label entry at quarter end, exit at quarter end + horizon
        g = pd.merge_asof(
            g.sort_values("quarter_end"),
            px[["date", "entry_price"]].rename(columns={"entry_price": "label_entry_price"}),
            left_on="quarter_end", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        g = pd.merge_asof(
            g.sort_values("target_date_1y"),
            px[["date", "entry_price"]].rename(columns={"entry_price": "exit_price_1y"}),
            left_on="target_date_1y", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        g = pd.merge_asof(
            g.sort_values("target_date_3y"),
            px[["date", "entry_price"]].rename(columns={"entry_price": "exit_price_3y"}),
            left_on="target_date_3y", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        g["fwd_return_1y"] = (g["exit_price_1y"] / g["label_entry_price"]) - 1
        g["fwd_return_3y"] = (g["exit_price_3y"] / g["label_entry_price"]) - 1
        parts.append(g.drop(columns=["label_entry_price", "exit_price_1y", "exit_price_3y"]))

    result = pd.concat(parts, ignore_index=True)

    result = compute_pit_value_ratios(result, splits_by_ticker=splits_by_ticker)

    spy = spy_daily_df[["date"]].copy()
    spy["Close"] = (
        spy_daily_df["Adj Close"] if "Adj Close" in spy_daily_df.columns
        else spy_daily_df["Close"] if "Close" in spy_daily_df.columns
        else np.nan
    )
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize().astype("datetime64[ns]")
    spy = spy.sort_values("date")
    if spy.empty:
        result["spy_fwd_return_1y"] = np.nan
        result["spy_fwd_return_3y"] = np.nan
    else:
        result = pd.merge_asof(
            result.sort_values("quarter_end"),
            spy.rename(columns={"Close": "spy_entry"}),
            left_on="quarter_end", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        result = pd.merge_asof(
            result.sort_values("target_date_1y"),
            spy.rename(columns={"Close": "spy_exit_1y"}),
            left_on="target_date_1y", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        result = pd.merge_asof(
            result.sort_values("target_date_3y"),
            spy.rename(columns={"Close": "spy_exit_3y"}),
            left_on="target_date_3y", right_on="date",
            direction="forward", tolerance=PRICE_MATCH_TOLERANCE,
        ).drop(columns=["date"])

        result["spy_fwd_return_1y"] = (result["spy_exit_1y"] / result["spy_entry"]) - 1
        result["spy_fwd_return_3y"] = (result["spy_exit_3y"] / result["spy_entry"]) - 1
    result["excess_return_1y"] = result["fwd_return_1y"] - result["spy_fwd_return_1y"]
    result["excess_return_3y"] = result["fwd_return_3y"] - result["spy_fwd_return_3y"]

    # One row per ticker-quarter only; late filings and pre-listing periods are
    # not valid training examples for a quarter-end-anchored label.
    first_trade = daily.groupby("ticker")["date"].min()
    first_trade = result["ticker"].map(first_trade)
    late_filing = (result["available_date"] - result["quarter_end"]).dt.days > MAX_FILING_LAG_DAYS
    pre_listing = first_trade.isna() | (result["quarter_end"] < first_trade)
    dropped = int((late_filing | pre_listing).sum())
    if dropped:
        logger.info(
            "Dropping %d rows: filed >%d days late or before first traded price",
            dropped, MAX_FILING_LAG_DAYS,
        )
        result = result.loc[~(late_filing | pre_listing)].copy()

    return result.drop(
        columns=["spy_entry", "spy_exit_1y", "spy_exit_3y", "target_date_1y", "target_date_3y"],
        errors="ignore",
    ).sort_values(["ticker", "quarter_end"]).reset_index(drop=True)
