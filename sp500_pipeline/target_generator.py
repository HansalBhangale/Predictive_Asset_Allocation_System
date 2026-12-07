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


def compute_targets(
    df: pd.DataFrame,
    daily_prices_df: pd.DataFrame,
    spy_daily_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute point-in-time forward 1Y and 3Y excess returns from daily prices."""
    result = df.copy()
    result["quarter_end"] = pd.to_datetime(result["quarter_end"]).dt.normalize()

    if "filing_date" in result.columns:
        result["available_date"] = pd.to_datetime(result["filing_date"]).dt.normalize()
        result["available_date"] = result["available_date"].fillna(
            result["quarter_end"] + pd.Timedelta(days=60)
        )
    else:
        result["available_date"] = result["quarter_end"] + pd.Timedelta(days=60)

    result["target_date_1y"] = result["available_date"] + pd.Timedelta(days=365)
    result["target_date_3y"] = result["available_date"] + pd.Timedelta(days=1095)

    result["available_date"] = result["available_date"].astype("datetime64[ns]")
    result["target_date_1y"] = result["target_date_1y"].astype("datetime64[ns]")
    result["target_date_3y"] = result["target_date_3y"].astype("datetime64[ns]")

    daily = daily_prices_df[["ticker", "date", "Close"]].copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize().astype("datetime64[ns]")

    parts = []
    for ticker, g in result.groupby("ticker"):
        g = g.sort_values("available_date").copy()
        px = daily[daily["ticker"] == ticker].sort_values("date")
        if px.empty:
            g["entry_price"] = np.nan
            g["fwd_return_1y"] = np.nan
            g["fwd_return_3y"] = np.nan
            parts.append(g)
            continue

        g = pd.merge_asof(
            g, px[["date", "Close"]].rename(columns={"Close": "entry_price"}),
            left_on="available_date", right_on="date",
            direction="forward", tolerance=pd.Timedelta(days=7),
        ).drop(columns=["date"])

        g = pd.merge_asof(
            g.sort_values("target_date_1y"),
            px[["date", "Close"]].rename(columns={"Close": "exit_price_1y"}),
            left_on="target_date_1y", right_on="date",
            direction="forward", tolerance=pd.Timedelta(days=7),
        ).drop(columns=["date"])

        g = pd.merge_asof(
            g.sort_values("target_date_3y"),
            px[["date", "Close"]].rename(columns={"Close": "exit_price_3y"}),
            left_on="target_date_3y", right_on="date",
            direction="forward", tolerance=pd.Timedelta(days=7),
        ).drop(columns=["date"])

        g["fwd_return_1y"] = (g["exit_price_1y"] / g["entry_price"]) - 1
        g["fwd_return_3y"] = (g["exit_price_3y"] / g["entry_price"]) - 1
        parts.append(g.drop(columns=["exit_price_1y", "exit_price_3y"]))

    result = pd.concat(parts, ignore_index=True)

    spy = spy_daily_df[["date", "Close"]].copy()
    spy["date"] = pd.to_datetime(spy["date"]).dt.normalize().astype("datetime64[ns]")
    spy = spy.sort_values("date")
    if spy.empty:
        result["spy_fwd_return_1y"] = np.nan
        result["spy_fwd_return_3y"] = np.nan
    else:
        result = pd.merge_asof(
            result.sort_values("available_date"),
            spy.rename(columns={"Close": "spy_entry"}),
            left_on="available_date", right_on="date",
            direction="forward", tolerance=pd.Timedelta(days=7),
        ).drop(columns=["date"])

        result = pd.merge_asof(
            result.sort_values("target_date_1y"),
            spy.rename(columns={"Close": "spy_exit_1y"}),
            left_on="target_date_1y", right_on="date",
            direction="forward", tolerance=pd.Timedelta(days=7),
        ).drop(columns=["date"])

        result = pd.merge_asof(
            result.sort_values("target_date_3y"),
            spy.rename(columns={"Close": "spy_exit_3y"}),
            left_on="target_date_3y", right_on="date",
            direction="forward", tolerance=pd.Timedelta(days=7),
        ).drop(columns=["date"])

        result["spy_fwd_return_1y"] = (result["spy_exit_1y"] / result["spy_entry"]) - 1
        result["spy_fwd_return_3y"] = (result["spy_exit_3y"] / result["spy_entry"]) - 1
    result["excess_return_1y"] = result["fwd_return_1y"] - result["spy_fwd_return_1y"]
    result["excess_return_3y"] = result["fwd_return_3y"] - result["spy_fwd_return_3y"]

    return result.drop(
        columns=["spy_entry", "spy_exit_1y", "spy_exit_3y", "target_date_1y", "target_date_3y"],
        errors="ignore",
    ).sort_values(["ticker", "quarter_end"]).reset_index(drop=True)
