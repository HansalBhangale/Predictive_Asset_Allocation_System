"""
Pre-Registered Out-of-Sample Walk-Forward Verdict Runner (2012-2026).

Usage:
    python -m evaluation.run_verdict
    python -m evaluation.run_verdict --pit-membership-csv data/sp500_pit_membership.csv
    python -m evaluation.run_verdict --pit-membership-csv data/sp500_pit_membership.csv --profiles Growth --null-draws 50 --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from composite.portfolio_enhanced import build_portfolio_enhanced, load_bond_scores
from composite.regime import detect_market_regime
from composite.scorer import compute_composite_scores
from composite.stock_risk import compute_stock_risk_scores
from evaluation.verdict_stats import (
    compute_turnover_cost,
    evaluate_profile_verdict,
    format_verdict_report,
    hash_json_file,
)
from services.data_registry import registry
from services.pit_backtest_service import latest_as_of, rebalance_dates

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("verdict")

TRADING_DAYS = 252
DEFAULT_CRITERIA_PATH = ROOT / "evaluation" / "verdict_criteria.json"
RESULTS_DIR = ROOT / "evaluation" / "results"


# ---------------------------------------------------------------------------
# Helpers: Git metadata, PIT membership, ETF price loader, Drifted Simulation
# ---------------------------------------------------------------------------


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "uncommitted"


def load_pit_membership(csv_path: Optional[str]) -> Optional[List[Tuple[pd.Timestamp, set]]]:
    """
    Load point-in-time S&P 500 constituent snapshots from a CSV with columns:
      - `date` (YYYY-MM-DD)
      - `tickers` (comma-separated list of tickers active on that date)
    Returns a sorted list of (date, ticker_set) tuples, or None if not provided.
    """
    if not csv_path:
        return None
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"PIT membership CSV not found: {path}")

    df = pd.read_csv(path)
    if "date" not in df.columns or "tickers" not in df.columns:
        raise ValueError("PIT membership CSV must contain 'date' and 'tickers' columns.")

    snapshots: List[Tuple[pd.Timestamp, set]] = []
    for _, row in df.iterrows():
        dt = pd.Timestamp(row["date"]).normalize()
        raw = str(row["tickers"])
        members = {t.strip().upper() for t in raw.split(",") if t.strip()}
        snapshots.append((dt, members))

    snapshots.sort(key=lambda x: x[0])
    return snapshots


def active_universe_as_of(
    pit_snapshots: Optional[List[Tuple[pd.Timestamp, set]]],
    as_of_ts: pd.Timestamp,
) -> Optional[set]:
    if not pit_snapshots:
        return None
    chosen: Optional[set] = None
    for dt, members in pit_snapshots:
        if dt <= as_of_ts:
            chosen = members
        else:
            break
    return chosen


def build_price_matrix(
    daily_prices: pd.DataFrame,
    spy_daily: pd.DataFrame,
    base_path: Path,
    extra_tickers: Sequence[str] = ("AGG", "BIL", "SHY", "AOK", "AOM", "AOR", "AOA"),
) -> pd.DataFrame:
    """
    Build a clean wide DataFrame of daily adjusted close prices indexed by normalized date.
    Pulls equities from `daily_prices`, SPY from `spy_daily`, bond ETFs from `.cache/bond_prices`,
    and auto-fetches any missing benchmark ETFs via yfinance (caching them locally).
    """
    frames: List[pd.DataFrame] = []

    if not daily_prices.empty and {"date", "ticker", "adj_close"}.issubset(daily_prices.columns):
        eq = daily_prices[["date", "ticker", "adj_close"]].copy()
        eq["date"] = pd.to_datetime(eq["date"]).dt.normalize()
        eq["ticker"] = eq["ticker"].astype(str).str.upper()
        frames.append(eq)

    if not spy_daily.empty:
        s = spy_daily.copy()
        col = (
            "adj_close"
            if "adj_close" in s.columns
            else ("Adj Close" if "Adj Close" in s.columns else "Close")
        )
        s_df = pd.DataFrame({
            "date": pd.to_datetime(s["date"]).dt.normalize(),
            "ticker": "SPY",
            "adj_close": pd.to_numeric(s[col], errors="coerce"),
        })
        frames.append(s_df)

    bond_cache = base_path / ".cache" / "bond_prices"
    bond_cache.mkdir(parents=True, exist_ok=True)
    daily_cache = base_path / "cache" / "daily_prices"

    loaded_tickers = set()
    for f in frames:
        loaded_tickers.update(f["ticker"].unique())

    for tkr in extra_tickers:
        t_up = tkr.upper()
        if t_up in loaded_tickers:
            continue

        csv_candidates = [bond_cache / f"{t_up}.csv", daily_cache / f"{t_up}.csv"]
        found_df: Optional[pd.DataFrame] = None
        for cand in csv_candidates:
            if cand.exists():
                raw = pd.read_csv(cand)
                d_col = "date" if "date" in raw.columns else ("Date" if "Date" in raw.columns else None)
                p_col = next(
                    (c for c in ("adj_close", "Adj Close", "close", "Close") if c in raw.columns),
                    None,
                )
                if d_col and p_col:
                    found_df = pd.DataFrame({
                        "date": pd.to_datetime(raw[d_col]).dt.normalize(),
                        "ticker": t_up,
                        "adj_close": pd.to_numeric(raw[p_col], errors="coerce"),
                    })
                    break

        if found_df is None:
            try:
                import yfinance as yf

                logger.info("Fetching missing benchmark ETF %s from yfinance...", t_up)
                hist = yf.download(t_up, start="2010-01-01", progress=False, auto_adjust=False)
                if not hist.empty:
                    hist = hist.reset_index()
                    if isinstance(hist.columns, pd.MultiIndex):
                        hist.columns = [c[0] for c in hist.columns]
                    p_col = "Adj Close" if "Adj Close" in hist.columns else "Close"
                    found_df = pd.DataFrame({
                        "date": pd.to_datetime(hist["Date"]).dt.normalize(),
                        "ticker": t_up,
                        "adj_close": pd.to_numeric(hist[p_col], errors="coerce"),
                    })
                    found_df.to_csv(bond_cache / f"{t_up}.csv", index=False)
            except Exception as exc:
                logger.warning("Could not load/fetch ETF %s: %s", t_up, exc)

        if found_df is not None and not found_df.empty:
            frames.append(found_df)
            loaded_tickers.add(t_up)

    all_long = pd.concat(frames, ignore_index=True).dropna(subset=["date", "ticker", "adj_close"])
    all_long = all_long.drop_duplicates(subset=["date", "ticker"], keep="last")
    wide = all_long.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    return wide


def simulate_quarterly_drifted_returns(
    segment_plans: List[Tuple[pd.Timestamp, pd.Timestamp, Dict[str, float]]],
    returns_wide: pd.DataFrame,
    rf_daily: pd.Series,
    bps_per_side: float = 10.0,
    annual_fee_bps: float = 25.0,
) -> pd.Series:
    """
    Simulate realistic daily portfolio returns across quarterly rebalance segments:
      - Tracks actual drifted dollar sleeve weights between rebalance dates (no daily reset).
      - Deducts `bps_per_side` turnover cost on actual drifted-to-target weight changes.
      - Accrues `annual_fee_bps` daily.
    """
    daily_fee = (annual_fee_bps / 10_000.0) / TRADING_DAYS
    drifted_weights: Optional[Dict[str, float]] = None
    out_chunks: List[pd.Series] = []

    for seg_start, seg_end, target_w in segment_plans:
        mask = (returns_wide.index > seg_start) & (returns_wide.index <= seg_end)
        seg_dates = returns_wide.index[mask]
        if len(seg_dates) == 0:
            continue

        clean_target = {k: float(v) for k, v in target_w.items() if float(v) > 1e-8}
        tot = sum(clean_target.values())
        if tot <= 0:
            clean_target = {"CASH": 1.0}
        else:
            clean_target = {k: v / tot for k, v in clean_target.items()}

        if drifted_weights is None:
            turnover_cost = sum(clean_target.values()) * (bps_per_side / 10_000.0)
        else:
            turnover_cost = compute_turnover_cost(
                drifted_weights, clean_target, bps_per_side=bps_per_side
            )

        tickers = list(clean_target.keys())
        sleeve_vals = np.array([clean_target[t] for t in tickers], dtype=float) * (1.0 - turnover_cost)
        prev_total = 1.0

        seg_rets = np.empty(len(seg_dates), dtype=float)
        rf_seg = rf_daily.reindex(seg_dates).fillna(0.0).to_numpy(dtype=float)

        ret_mat = np.zeros((len(seg_dates), len(tickers)), dtype=float)
        for j, t in enumerate(tickers):
            if t == "CASH":
                ret_mat[:, j] = rf_seg
            elif t in returns_wide.columns:
                ret_mat[:, j] = returns_wide.loc[seg_dates, t].fillna(0.0).to_numpy(dtype=float)
            else:
                ret_mat[:, j] = rf_seg

        for d_idx in range(len(seg_dates)):
            sleeve_vals *= 1.0 + ret_mat[d_idx]
            curr_total = float(sleeve_vals.sum())
            gross_ret = (curr_total / prev_total) - 1.0 if prev_total > 0 else 0.0
            net_ret = (1.0 + gross_ret) * (1.0 - daily_fee) - 1.0
            seg_rets[d_idx] = net_ret
            prev_total = curr_total

        if prev_total > 0:
            drifted_weights = {
                tickers[j]: float(sleeve_vals[j] / prev_total) for j in range(len(tickers))
            }
        else:
            drifted_weights = dict(clean_target)

        out_chunks.append(pd.Series(seg_rets, index=seg_dates))

    if not out_chunks:
        return pd.Series(dtype=float)
    combined = pd.concat(out_chunks).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


# ---------------------------------------------------------------------------
# Yearly Expanding-Window Model Retraining (Strict label_end_date < t purge)
# ---------------------------------------------------------------------------


def prepare_technical_training_table(
    tech_df: pd.DataFrame,
    prices_wide: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach forward 252-trading-day excess return rank and exact `label_end_date`
    to `tech_df` using `prices_wide` so technical models train strictly on purged labels.
    """
    df = tech_df.copy()
    df["obs_date"] = pd.to_datetime(df["quarter_end"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["ticker", "obs_date"]).copy()
    df["ticker"] = df["ticker"].astype(str).str.upper()

    trading_days = prices_wide.index
    spy_px = prices_wide["SPY"] if "SPY" in prices_wide.columns else None
    if spy_px is None:
        raise ValueError("SPY prices missing from price matrix; cannot compute technical targets.")

    unique_dates = sorted(df["obs_date"].unique())
    date_to_fwd: Dict[pd.Timestamp, Tuple[pd.Timestamp, pd.Timestamp, float]] = {}
    for dt in unique_dates:
        pos = int(trading_days.searchsorted(dt, side="left"))
        if pos >= len(trading_days):
            continue
        t0 = trading_days[pos]
        t1_pos = pos + TRADING_DAYS
        if t1_pos >= len(trading_days):
            continue
        t1 = trading_days[t1_pos]
        spy_r = float(spy_px.iloc[t1_pos] / spy_px.iloc[pos] - 1.0)
        date_to_fwd[dt] = (t0, t1, spy_r)

    valid_dates = set(date_to_fwd.keys())
    df = df[df["obs_date"].isin(valid_dates)].copy()

    t0_list = [date_to_fwd[d][0] for d in df["obs_date"]]
    t1_list = [date_to_fwd[d][1] for d in df["obs_date"]]
    spy_r_arr = np.array([date_to_fwd[d][2] for d in df["obs_date"]], dtype=float)

    px_t0 = np.array(
        [
            prices_wide.at[t0, tkr] if tkr in prices_wide.columns else np.nan
            for t0, tkr in zip(t0_list, df["ticker"])
        ],
        dtype=float,
    )
    px_t1 = np.array(
        [
            prices_wide.at[t1, tkr] if tkr in prices_wide.columns else np.nan
            for t1, tkr in zip(t1_list, df["ticker"])
        ],
        dtype=float,
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        stock_r = (px_t1 / px_t0) - 1.0
    excess_r = stock_r - spy_r_arr

    df["label_end_date"] = pd.to_datetime(t1_list)
    df["excess_return_1y"] = excess_r
    df = df.dropna(subset=["excess_return_1y"]).copy()
    df["target_rank"] = df.groupby("obs_date")["excess_return_1y"].rank(pct=True)
    return df.reset_index(drop=True)


def prepare_fundamental_training_table(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare fundamental training rows with exact `obs_date` (`available_date` -> `filing_date`
    -> `quarter_end`) and `label_end_date = obs_date + 365 days`.
    """
    df = fund_df.copy()
    date_col = next(
        (c for c in ("available_date", "filing_date", "quarter_end") if c in df.columns),
        None,
    )
    if not date_col:
        raise ValueError("Fundamental dataset lacks a valid observation date column.")

    df["obs_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    df = df.dropna(subset=["ticker", "obs_date"]).copy()
    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["label_end_date"] = df["obs_date"] + pd.Timedelta(days=365)

    if "excess_return_1y" in df.columns:
        df["excess_return_1y"] = pd.to_numeric(df["excess_return_1y"], errors="coerce")

    if "excess_return_1y_rank" in df.columns:
        df["target_rank"] = pd.to_numeric(df["excess_return_1y_rank"], errors="coerce")
    elif "excess_return_1y" in df.columns:
        df["target_rank"] = df.groupby("quarter_end")["excess_return_1y"].rank(pct=True)
    else:
        raise ValueError("Fundamental dataset lacks 'excess_return_1y_rank' or 'excess_return_1y'.")

    return df.dropna(subset=["target_rank"]).reset_index(drop=True)


def fit_purged_lgbm(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    cutoff_date: pd.Timestamp,
    seed: int = 42,
) -> Optional[Tuple[lgb.LGBMRegressor, pd.Series, pd.Series, pd.Series]]:
    """
    Fit an expanding-window LightGBM rank/excess-return regressor strictly on rows where
    `label_end_date < cutoff_date`. All winsorization bounds and medians are fit on train only.
    """
    usable_cols = [c for c in feature_cols if c in train_df.columns]
    if not usable_cols:
        return None

    sub = train_df[train_df["label_end_date"] < cutoff_date]
    if len(sub) < 250:
        return None

    X = sub[usable_cols].apply(pd.to_numeric, errors="coerce")
    y = sub["target_rank"].to_numpy(dtype=float)

    q_low = X.quantile(0.01)
    q_high = X.quantile(0.99)
    X_clipped = X.clip(lower=q_low, upper=q_high, axis=1)
    medians = X_clipped.median().fillna(0.0)
    X_imp = X_clipped.fillna(medians)

    model = lgb.LGBMRegressor(
        n_estimators=220,
        learning_rate=0.03,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        min_child_samples=40,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_imp, y)
    return model, q_low, q_high, medians


def score_snapshot(
    latest_df: pd.DataFrame,
    fitted_bundle: Optional[Tuple[lgb.LGBMRegressor, pd.Series, pd.Series, pd.Series]],
    feature_cols: List[str],
) -> Dict[str, float]:
    """Score cross-section at rebalance date t using train-fitted clip bounds and medians."""
    if fitted_bundle is None or latest_df.empty:
        return {}
    model, q_low, q_high, medians = fitted_bundle
    usable_cols = list(medians.index)
    X = latest_df[usable_cols].apply(pd.to_numeric, errors="coerce")
    X_clipped = X.clip(lower=q_low, upper=q_high, axis=1)
    X_imp = X_clipped.fillna(medians)

    raw_preds = model.predict(X_imp)
    s = pd.Series(raw_preds, index=latest_df["ticker"].astype(str).str.upper())
    pct_scores = s.rank(pct=True) * 100.0
    return {str(t): float(v) for t, v in pct_scores.items()}


# ---------------------------------------------------------------------------
# Worker for 500-Draw Random Null Portfolios (Windows-safe shared pickle)
# ---------------------------------------------------------------------------


_WORKER_STATE: Dict = {}


def _init_null_worker(state_path: str) -> None:
    global _WORKER_STATE
    with open(state_path, "rb") as fh:
        _WORKER_STATE = pickle.load(fh)


def _evaluate_null_batch(
    batch_seeds: List[int],
    risk_score: float,
    bps_per_side: float,
    annual_fee_bps: float,
) -> List[Tuple[float, float]]:
    """Run a batch of random-null portfolio simulations across all quarters."""
    from evaluation.verdict_stats import summarize_returns

    quarter_contexts = _WORKER_STATE["null_contexts"]
    returns_wide = _WORKER_STATE["returns_wide"]
    rf_daily = _WORKER_STATE["rf_daily"]
    prices_all = _WORKER_STATE["prices_all"]
    spy_all = _WORKER_STATE["spy_all"]
    fund_all = _WORKER_STATE["fund_all"]
    bond_scores = _WORKER_STATE["bond_scores"]

    out: List[Tuple[float, float]] = []
    for seed in batch_seeds:
        rng = np.random.default_rng(seed)
        seg_plans: List[Tuple[pd.Timestamp, pd.Timestamp, Dict[str, float]]] = []

        for ctx in quarter_contexts:
            tickers: List[str] = ctx["tickers"]
            if not tickers:
                seg_plans.append((ctx["seg_start"], ctx["seg_end"], {"CASH": 1.0}))
                continue

            rand_vals = rng.uniform(0.0, 100.0, size=len(tickers))
            rand_scores = dict(zip(tickers, rand_vals.tolist()))
            comp_df = compute_composite_scores(
                rand_scores,
                rand_scores,
                sentiment_scores=None,
                fund_weight=0.5,
                tech_weight=0.5,
                sentiment_weight=0.0,
            )
            port = build_portfolio_enhanced(
                composite_df=comp_df,
                stock_risk_df=ctx["stock_risk"],
                investor_risk_score=risk_score,
                capital=100_000.0,
                fundamental_df=fund_all.iloc[: ctx["fund_end_idx"]],
                daily_prices=prices_all.iloc[: ctx["prices_end_idx"]],
                spy_daily=spy_all.iloc[: ctx["spy_end_idx"]],
                max_stocks=10,
                as_of_date=ctx["as_of_str"],
                bond_scores=bond_scores,
                equity_exposure=ctx["equity_exposure"],
            )
            if "error" in port:
                target_w = {"CASH": 1.0}
            else:
                target_w = {
                    str(a["ticker"]).upper(): float(a.get("weight_pct", 0.0)) / 100.0
                    for a in port.get("allocations", [])
                }
                cw = float(port.get("cash_weight", 0.0)) / 100.0
                if cw > 1e-6:
                    target_w["CASH"] = cw

            seg_plans.append((ctx["seg_start"], ctx["seg_end"], target_w))

        null_ret = simulate_quarterly_drifted_returns(
            seg_plans,
            returns_wide=returns_wide,
            rf_daily=rf_daily,
            bps_per_side=bps_per_side,
            annual_fee_bps=annual_fee_bps,
        )
        s = summarize_returns(null_ret, rf_daily=rf_daily)
        out.append((s.sharpe, s.cagr))
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def run_verdict(
    criteria_path: Path,
    pit_membership_csv: Optional[str] = None,
    selected_profiles: Optional[List[str]] = None,
    null_draws_override: Optional[int] = None,
    workers: int = 1,
) -> Dict:
    global _WORKER_STATE

    criteria = json.loads(criteria_path.read_text(encoding="utf-8"))
    win = criteria["window"]
    costs = criteria["costs"]
    start_date = win["start_date"]
    end_date = win["end_date"]
    bps_per_side = float(costs["trading_cost_bps_per_side"])
    annual_fee_bps = float(costs["platform_fee_annual_bps"])
    blend_bps = float(costs.get("blend_rebalance_bps_per_side", bps_per_side))
    n_null_draws = (
        int(null_draws_override)
        if null_draws_override is not None
        else int(criteria["random_null"]["n_draws"])
    )
    base_seed = int(criteria["random_null"]["seed"])

    pit_snapshots = load_pit_membership(pit_membership_csv)
    if pit_snapshots is None:
        logger.warning(
            "No --pit-membership-csv supplied; using current S&P 500 universe (survivorship caveat)."
        )

    if not registry.is_loaded:
        logger.info("Loading DataRegistry datasets...")
        registry.load_all()

    prices_wide = build_price_matrix(
        registry.daily_prices, registry.spy_daily, registry.base_path
    )
    returns_wide = prices_wide.pct_change(fill_method=None).fillna(0.0)

    if "BIL" in returns_wide.columns and (prices_wide["BIL"].notna().sum() > 250):
        rf_daily = returns_wide["BIL"].copy()
        rf_ticker = "BIL"
    elif "SHY" in returns_wide.columns and (prices_wide["SHY"].notna().sum() > 250):
        rf_daily = returns_wide["SHY"].copy()
        rf_ticker = "SHY"
    else:
        rf_daily = pd.Series(0.04 / TRADING_DAYS, index=returns_wide.index)
        rf_ticker = "4%_PROXY"
    logger.info("Risk-free / cash sleeve benchmark series: %s", rf_ticker)

    logger.info("Preparing purged training tables (fundamental & technical)...")
    fund_train_table = prepare_fundamental_training_table(registry.fund_df)
    tech_train_table = prepare_technical_training_table(registry.tech_df, prices_wide)

    # Filter training rows strictly to active PIT S&P 500 constituents and re-rank targets
    if pit_snapshots is not None:
        def _filter_pit_rows(df: pd.DataFrame, rerank_col: str) -> pd.DataFrame:
            keep = np.zeros(len(df), dtype=bool)
            for dt, grp_idx in df.groupby("obs_date").groups.items():
                members = active_universe_as_of(pit_snapshots, pd.Timestamp(dt))
                if members:
                    keep[grp_idx] = df.loc[grp_idx, "ticker"].isin(members).to_numpy()
            filtered = df.loc[keep].copy()
            if "excess_return_1y" in filtered.columns and rerank_col in filtered.columns:
                filtered["target_rank"] = (
                    filtered.groupby(rerank_col)["excess_return_1y"].rank(pct=True)
                )
            return filtered.dropna(subset=["target_rank"]).reset_index(drop=True)

        f_before, t_before = len(fund_train_table), len(tech_train_table)
        fund_train_table = _filter_pit_rows(fund_train_table, rerank_col="quarter_end")
        tech_train_table = _filter_pit_rows(tech_train_table, rerank_col="obs_date")
        logger.info(
            "PIT-filtered training tables: fund %d -> %d rows, tech %d -> %d rows",
            f_before,
            len(fund_train_table),
            t_before,
            len(tech_train_table),
        )

    rebals = rebalance_dates(registry.daily_prices, start_date, end_date)
    all_trading_days = prices_wide.index[
        (prices_wide.index >= pd.Timestamp(start_date))
        & (prices_wide.index <= pd.Timestamp(end_date))
    ]
    last_day = all_trading_days.max()
    logger.info(
        "Walk-forward window: %s -> %s (%d quarterly rebalances)",
        start_date,
        last_day.date(),
        len(rebals),
    )

    yearly_models: Dict[int, Tuple[Optional[Tuple], Optional[Tuple]]] = {}
    quarter_contexts: List[Dict] = []

    daily_prices_norm = registry.daily_prices.copy()
    daily_prices_norm["date"] = pd.to_datetime(daily_prices_norm["date"], errors="coerce").dt.normalize()
    daily_prices_norm["ticker"] = daily_prices_norm["ticker"].astype(str).str.upper()
    daily_prices_norm = daily_prices_norm.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    prices_dates_idx = daily_prices_norm["date"].to_numpy()

    spy_norm = registry.spy_daily.copy()
    spy_norm["date"] = pd.to_datetime(spy_norm["date"], errors="coerce").dt.normalize()
    spy_norm = spy_norm.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    spy_dates_idx = spy_norm["date"].to_numpy()

    fund_date_col = next(
        (c for c in ("available_date", "filing_date", "quarter_end") if c in registry.fund_df.columns),
        "quarter_end",
    )
    fund_norm = registry.fund_df.copy()
    fund_norm["_pit_dt"] = pd.to_datetime(fund_norm[fund_date_col], errors="coerce").dt.normalize()
    fund_norm = fund_norm.dropna(subset=["_pit_dt"]).sort_values("_pit_dt").reset_index(drop=True)
    fund_dates_idx = fund_norm["_pit_dt"].to_numpy()
    fund_norm = fund_norm.drop(columns=["_pit_dt"])

    tech_norm = registry.tech_df.copy()
    tech_norm["_pit_dt"] = pd.to_datetime(tech_norm["quarter_end"], errors="coerce").dt.normalize()
    tech_norm = tech_norm.dropna(subset=["_pit_dt"]).sort_values("_pit_dt").reset_index(drop=True)
    tech_dates_idx = tech_norm["_pit_dt"].to_numpy()
    tech_norm = tech_norm.drop(columns=["_pit_dt"])

    bond_scores_static = load_bond_scores(registry.base_path)

    for idx, rebal in enumerate(rebals):
        seg_end = rebals[idx + 1] if idx + 1 < len(rebals) else last_day
        yr = rebal.year
        if yr not in yearly_models:
            logger.info("Retraining yearly expanding-window models strictly purged before %s...", rebal.date())
            f_bundle = fit_purged_lgbm(
                fund_train_table, registry.fund_features, cutoff_date=rebal, seed=base_seed + yr
            )
            t_bundle = fit_purged_lgbm(
                tech_train_table, registry.tech_features, cutoff_date=rebal, seed=base_seed + yr + 100
            )
            yearly_models[yr] = (f_bundle, t_bundle)

        f_bundle, t_bundle = yearly_models[yr]
        rebal_np = np.datetime64(rebal)

        fund_end_idx = int(np.searchsorted(fund_dates_idx, rebal_np, side="right"))
        tech_end_idx = int(np.searchsorted(tech_dates_idx, rebal_np, side="right"))
        prices_end_idx = int(np.searchsorted(prices_dates_idx, rebal_np, side="right"))
        spy_end_idx = int(np.searchsorted(spy_dates_idx, rebal_np, side="right"))

        fund_hist = fund_norm.iloc[:fund_end_idx]
        tech_hist = tech_norm.iloc[:tech_end_idx]
        prices_hist = daily_prices_norm.iloc[:prices_end_idx]
        spy_hist = spy_norm.iloc[:spy_end_idx]

        fund_latest = latest_as_of(fund_hist, str(rebal.date()), fund_date_col)
        tech_latest = latest_as_of(tech_hist, str(rebal.date()), "quarter_end")

        pit_members = active_universe_as_of(pit_snapshots, rebal)
        if pit_members is not None:
            fund_latest = fund_latest[fund_latest["ticker"].astype(str).str.upper().isin(pit_members)]
            tech_latest = tech_latest[tech_latest["ticker"].astype(str).str.upper().isin(pit_members)]
            prices_for_risk = prices_hist[prices_hist["ticker"].isin(pit_members)]
            fund_for_risk = fund_hist[fund_hist["ticker"].astype(str).str.upper().isin(pit_members)]
        else:
            prices_for_risk = prices_hist
            fund_for_risk = fund_hist

        regime = detect_market_regime(spy_hist)
        f_scores = score_snapshot(fund_latest, f_bundle, registry.fund_features)
        t_scores = score_snapshot(tech_latest, t_bundle, registry.tech_features)

        comp_df = compute_composite_scores(
            f_scores,
            t_scores,
            sentiment_scores=None,
            fund_weight=float(regime["fund_weight"]),
            tech_weight=float(regime["tech_weight"]),
            sentiment_weight=0.0,
        )
        stock_risk = compute_stock_risk_scores(prices_for_risk, spy_hist, fund_for_risk)
        eligible_tickers = (
            sorted(comp_df["ticker"].astype(str).str.upper().unique().tolist())
            if comp_df is not None and not comp_df.empty
            else []
        )

        quarter_contexts.append({
            "seg_start": rebal,
            "seg_end": seg_end,
            "as_of_str": str(rebal.date()),
            "comp_df": comp_df,
            "stock_risk": stock_risk,
            "fund_end_idx": fund_end_idx,
            "prices_end_idx": prices_end_idx,
            "spy_end_idx": spy_end_idx,
            "equity_exposure": float(regime["equity_exposure"]),
            "tickers": eligible_tickers,
        })

    null_contexts = [
        {k: v for k, v in ctx.items() if k != "comp_df"}
        for ctx in quarter_contexts
    ]
    shared_state = {
        "null_contexts": null_contexts,
        "returns_wide": returns_wide,
        "rf_daily": rf_daily,
        "prices_all": daily_prices_norm,
        "spy_all": spy_norm,
        "fund_all": fund_norm,
        "bond_scores": bond_scores_static,
    }

    profiles = criteria["profiles"]
    if selected_profiles:
        wanted = {p.lower() for p in selected_profiles}
        profiles = [p for p in profiles if p["name"].lower() in wanted]

    verdict_results: List[Dict] = []
    state_file_path: Optional[str] = None
    pool: Optional[ProcessPoolExecutor] = None

    try:
        if n_null_draws > 0:
            if workers <= 1:
                _WORKER_STATE = shared_state
            else:
                fd, state_file_path = tempfile.mkstemp(prefix="verdict_state_", suffix=".pkl")
                os.close(fd)
                with open(state_file_path, "wb") as fh:
                    pickle.dump(shared_state, fh, protocol=pickle.HIGHEST_PROTOCOL)
                pool = ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_init_null_worker,
                    initargs=(state_file_path,),
                )

        for prof in profiles:
            p_name = prof["name"]
            r_score = float(prof["risk_score"])
            etf_ticker = str(prof["allocation_etf"]).upper()
            logger.info("=== Evaluating Profile: %s (risk_score=%.0f, ETF=%s) ===", p_name, r_score, etf_ticker)

            port_plans: List[Tuple[pd.Timestamp, pd.Timestamp, Dict[str, float]]] = []
            blend_plans: List[Tuple[pd.Timestamp, pd.Timestamp, Dict[str, float]]] = []

            for ctx in quarter_contexts:
                comp_df = ctx["comp_df"]
                if comp_df is None or comp_df.empty:
                    port_plans.append((ctx["seg_start"], ctx["seg_end"], {"CASH": 1.0}))
                    blend_plans.append((ctx["seg_start"], ctx["seg_end"], {"CASH": 1.0}))
                    continue

                port = build_portfolio_enhanced(
                    composite_df=comp_df,
                    stock_risk_df=ctx["stock_risk"],
                    investor_risk_score=r_score,
                    capital=100_000.0,
                    fundamental_df=fund_norm.iloc[: ctx["fund_end_idx"]],
                    daily_prices=daily_prices_norm.iloc[: ctx["prices_end_idx"]],
                    spy_daily=spy_norm.iloc[: ctx["spy_end_idx"]],
                    max_stocks=10,
                    as_of_date=ctx["as_of_str"],
                    bond_scores=bond_scores_static,
                    equity_exposure=ctx["equity_exposure"],
                )

                if "error" in port:
                    logger.warning("Rebalance %s skipped for %s: %s", ctx["as_of_str"], p_name, port["error"])
                    port_plans.append((ctx["seg_start"], ctx["seg_end"], {"CASH": 1.0}))
                    blend_plans.append((ctx["seg_start"], ctx["seg_end"], {"CASH": 1.0}))
                    continue

                target_w: Dict[str, float] = {}
                eq_sum = 0.0
                bd_sum = 0.0
                for a in port.get("allocations", []):
                    tkr = str(a["ticker"]).upper()
                    w = float(a.get("weight_pct", 0.0)) / 100.0
                    target_w[tkr] = w
                    if str(a.get("type", "Equity")).lower() == "bond":
                        bd_sum += w
                    else:
                        eq_sum += w

                cash_w = max(0.0, 1.0 - eq_sum - bd_sum)
                if cash_w > 1e-6:
                    target_w["CASH"] = cash_w

                port_plans.append((ctx["seg_start"], ctx["seg_end"], target_w))

                blend_w: Dict[str, float] = {}
                if eq_sum > 1e-6:
                    blend_w["SPY"] = eq_sum
                if bd_sum > 1e-6:
                    blend_w["AGG" if "AGG" in returns_wide.columns else "CASH"] = bd_sum
                if cash_w > 1e-6:
                    blend_w["CASH"] = cash_w
                blend_plans.append((ctx["seg_start"], ctx["seg_end"], blend_w))

            port_daily = simulate_quarterly_drifted_returns(
                port_plans,
                returns_wide=returns_wide,
                rf_daily=rf_daily,
                bps_per_side=bps_per_side,
                annual_fee_bps=annual_fee_bps,
            )
            blend_daily = simulate_quarterly_drifted_returns(
                blend_plans,
                returns_wide=returns_wide,
                rf_daily=rf_daily,
                bps_per_side=blend_bps,
                annual_fee_bps=0.0,
            )
            etf_daily = (
                returns_wide[etf_ticker].reindex(port_daily.index).dropna()
                if etf_ticker in returns_wide.columns
                else None
            )

            null_sharpes: List[float] = []
            null_cagrs: List[float] = []
            if n_null_draws > 0:
                logger.info("Running %d random-null draws for %s (workers=%d)...", n_null_draws, p_name, workers)
                seeds = [base_seed + int(r_score) * 10_000 + i for i in range(n_null_draws)]
                if pool is None:
                    pairs = _evaluate_null_batch(seeds, r_score, bps_per_side, annual_fee_bps)
                    for sh, cg in pairs:
                        null_sharpes.append(sh)
                        null_cagrs.append(cg)
                else:
                    chunk_size = max(1, int(np.ceil(len(seeds) / (workers * 2))))
                    batches = [seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)]
                    futs = [
                        pool.submit(_evaluate_null_batch, b, r_score, bps_per_side, annual_fee_bps)
                        for b in batches
                    ]
                    for fut in as_completed(futs):
                        for sh, cg in fut.result():
                            null_sharpes.append(sh)
                            null_cagrs.append(cg)

            prof_verdict = evaluate_profile_verdict(
                profile_name=p_name,
                port_returns=port_daily,
                blend_returns=blend_daily,
                etf_name=etf_ticker,
                etf_returns=etf_daily,
                rf_daily=rf_daily,
                random_null_sharpes=null_sharpes,
                random_null_cagrs=null_cagrs,
                criteria=criteria,
            )
            verdict_results.append(prof_verdict)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if state_file_path and os.path.exists(state_file_path):
            os.remove(state_file_path)

    report_text = format_verdict_report(verdict_results, criteria_path)
    print("\n" + report_text)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact = {
        "generated_at_utc": ts,
        "git_head": _git_head_sha(),
        "criteria_sha256": hash_json_file(criteria_path),
        "pit_membership_supplied": pit_snapshots is not None,
        "rf_series": rf_ticker,
        "results": verdict_results,
    }
    json_out = RESULTS_DIR / f"verdict_{ts}.json"
    txt_out = RESULTS_DIR / f"verdict_{ts}.txt"
    json_out.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    txt_out.write_text(report_text + "\n", encoding="utf-8")
    logger.info("Saved verdict artifacts -> %s and %s", json_out, txt_out)
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-registered OOS walk-forward verdict test.")
    parser.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA_PATH)
    parser.add_argument("--pit-membership-csv", type=str, default=None)
    parser.add_argument("--profiles", nargs="*", default=None, help="Subset of profile names to run")
    parser.add_argument("--null-draws", type=int, default=None, help="Override random-null draw count")
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Worker processes for random-null simulation",
    )
    args = parser.parse_args()

    run_verdict(
        criteria_path=args.criteria,
        pit_membership_csv=args.pit_membership_csv,
        selected_profiles=args.profiles,
        null_draws_override=args.null_draws,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()