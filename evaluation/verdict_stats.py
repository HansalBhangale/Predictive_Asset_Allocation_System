"""
Pre-registered statistical verdict engine for out-of-sample walk-forward evaluation.

Evaluates a strategy return stream against:
  1. Risk-matched passive blend (SPY / AGG / BIL at profile glide-path weights)
  2. Real off-the-shelf allocation ETF (AOK / AOM / AOR / AOA)
  3. 500-draw random-stock null portfolio (same rules, buckets, HRP, glide path, costs)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass
class ReturnSummary:
    cagr: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    worst_12m_return: float
    n_days: int


def hash_json_file(path: str | Path) -> str:
    raw = Path(path).read_bytes()
    return hashlib.sha256(raw).hexdigest()[:12]


def compute_turnover_cost(
    drifted_weights: Dict[str, float],
    target_weights: Dict[str, float],
    bps_per_side: float = 10.0,
) -> float:
    """
    Two-way notional traded * bps_per_side.
    Example: rotating 100% from A to B gives |0-1| + |1-0| = 2.0 -> 20 bps total.
    """
    tickers = set(drifted_weights.keys()) | set(target_weights.keys())
    two_way_notional = sum(
        abs(target_weights.get(t, 0.0) - drifted_weights.get(t, 0.0)) for t in tickers
    )
    return two_way_notional * (bps_per_side / 10_000.0)


def summarize_returns(
    returns: pd.Series,
    rf_daily: Optional[pd.Series] = None,
) -> ReturnSummary:
    r = returns.dropna()
    n = len(r)
    if n < 2:
        return ReturnSummary(0.0, 0.0, 0.0, 0.0, 0.0, n)

    cum = (1.0 + r).cumprod()
    if isinstance(r.index, pd.DatetimeIndex) and n > 20:
        years = max((r.index[-1] - r.index[0]).days / 365.25, n / TRADING_DAYS)
    else:
        years = n / TRADING_DAYS

    total_mult = float(cum.iloc[-1])
    cagr = (total_mult ** (1.0 / years) - 1.0) if total_mult > 0 and years > 0 else -1.0

    rf = rf_daily.reindex(r.index).fillna(0.0) if rf_daily is not None else pd.Series(0.0, index=r.index)
    excess = r - rf
    vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))
    excess_vol = float(excess.std(ddof=1) * np.sqrt(TRADING_DAYS))
    sharpe = float((excess.mean() * TRADING_DAYS) / excess_vol) if excess_vol > 1e-12 else 0.0

    dd = cum / cum.cummax() - 1.0
    max_dd = float(dd.min())

    if n >= TRADING_DAYS:
        rolling_12m = cum / cum.shift(TRADING_DAYS) - 1.0
        worst_12m = float(rolling_12m.dropna().min())
    else:
        worst_12m = float(total_mult - 1.0)

    return ReturnSummary(
        cagr=cagr,
        annual_vol=vol,
        sharpe=sharpe,
        max_drawdown=max_dd,
        worst_12m_return=worst_12m,
        n_days=n,
    )


def newey_west_alpha_tstat(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    rf_daily: Optional[pd.Series] = None,
    max_lags: Optional[int] = None,
) -> Dict[str, float]:
    """
    OLS regression: (r_p - r_f) = alpha + beta * (r_b - r_f) + eps
    with Newey-West (1987) Bartlett-kernel HAC standard errors.
    """
    df = pd.DataFrame({"p": port_returns, "b": bench_returns}).dropna()
    T = len(df)
    if T < 30:
        return {"alpha_ann": 0.0, "beta": 0.0, "se_ann": 0.0, "t_stat": 0.0, "lags": 0}

    rf = (
        rf_daily.reindex(df.index).fillna(0.0).to_numpy(dtype=float)
        if rf_daily is not None
        else np.zeros(T, dtype=float)
    )
    y = df["p"].to_numpy(dtype=float) - rf
    x_bench = df["b"].to_numpy(dtype=float) - rf
    X = np.column_stack([np.ones(T, dtype=float), x_bench])
    k = X.shape[1]

    XtX_inv = np.linalg.pinv(X.T @ X)
    coef = XtX_inv @ (X.T @ y)
    resid = y - X @ coef

    L = int(np.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0)))) if max_lags is None else int(max_lags)
    L = max(1, min(L, T - 2))

    # Score vectors u_t = e_t * x_t
    U = X * resid[:, None]
    omega = U.T @ U
    for lag in range(1, L + 1):
        weight = 1.0 - lag / (L + 1.0)
        gamma = U[lag:].T @ U[:-lag]
        omega += weight * (gamma + gamma.T)

    # Finite-sample DOF correction T / (T - k)
    cov_nw = (T / max(T - k, 1)) * (XtX_inv @ omega @ XtX_inv)
    se_alpha_daily = float(np.sqrt(max(cov_nw[0, 0], 0.0)))
    alpha_daily = float(coef[0])
    t_stat = alpha_daily / se_alpha_daily if se_alpha_daily > 1e-14 else 0.0

    return {
        "alpha_ann": alpha_daily * TRADING_DAYS,
        "beta": float(coef[1]),
        "se_ann": se_alpha_daily * TRADING_DAYS,
        "t_stat": float(t_stat),
        "lags": L,
    }


def block_bootstrap_sharpe_prob(
    port_returns: pd.Series,
    bench_returns: pd.Series,
    rf_daily: Optional[pd.Series] = None,
    n_resamples: int = 2000,
    block_size: int = 21,
    seed: int = 20261210,
) -> float:
    """
    Paired circular block bootstrap probability that Sharpe(portfolio) > Sharpe(benchmark).
    Pairing preserves contemporaneous correlation; blocking preserves vol clustering.
    """
    df = pd.DataFrame({"p": port_returns, "b": bench_returns}).dropna()
    T = len(df)
    if T < block_size:
        return 0.0

    rf = (
        rf_daily.reindex(df.index).fillna(0.0).to_numpy(dtype=float)
        if rf_daily is not None
        else np.zeros(T, dtype=float)
    )
    ep = df["p"].to_numpy(dtype=float) - rf
    eb = df["b"].to_numpy(dtype=float) - rf

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block_size))
    offsets = np.arange(block_size)

    wins = 0
    for _ in range(n_resamples):
        starts = rng.integers(0, T, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:T] % T
        sp_p = ep[idx]
        sp_b = eb[idx]
        std_p = sp_p.std(ddof=1)
        std_b = sp_b.std(ddof=1)
        sh_p = (sp_p.mean() / std_p) if std_p > 1e-12 else 0.0
        sh_b = (sp_b.mean() / std_b) if std_b > 1e-12 else 0.0
        if sh_p > sh_b:
            wins += 1

    return wins / float(n_resamples)


def evaluate_profile_verdict(
    profile_name: str,
    port_returns: pd.Series,
    blend_returns: pd.Series,
    etf_name: str,
    etf_returns: Optional[pd.Series],
    rf_daily: Optional[pd.Series],
    random_null_sharpes: Sequence[float],
    random_null_cagrs: Sequence[float],
    criteria: Dict,
) -> Dict:
    """Evaluate all 6 pre-registered pass/fail criteria for one risk profile."""
    common_idx = port_returns.dropna().index.intersection(blend_returns.dropna().index)
    p_ret = port_returns.loc[common_idx]
    b_ret = blend_returns.loc[common_idx]
    rf = rf_daily.reindex(common_idx).fillna(0.0) if rf_daily is not None else None

    p_sum = summarize_returns(p_ret, rf)
    b_sum = summarize_returns(b_ret, rf)
    etf_sum = (
        summarize_returns(etf_returns.reindex(common_idx).dropna(), rf)
        if etf_returns is not None and not etf_returns.empty
        else None
    )

    th = criteria["thresholds"]
    boot_cfg = criteria["bootstrap"]

    boot_prob = block_bootstrap_sharpe_prob(
        p_ret,
        b_ret,
        rf_daily=rf,
        n_resamples=boot_cfg["n_resamples"],
        block_size=boot_cfg["block_size_days"],
        seed=boot_cfg["seed"],
    )
    nw = newey_west_alpha_tstat(p_ret, b_ret, rf_daily=rf)

    # Random-null percentile (evaluated on Net Sharpe, plus CAGR for visibility)
    null_sh = np.asarray(random_null_sharpes, dtype=float)
    null_cg = np.asarray(random_null_cagrs, dtype=float)
    null_sharpe_pct = float(np.mean(null_sh <= p_sum.sharpe) * 100.0) if len(null_sh) else np.nan
    null_cagr_pct = float(np.mean(null_cg <= p_sum.cagr) * 100.0) if len(null_cg) else np.nan

    # Sub-period consistency
    sub_results = []
    sub_wins = 0
    win_metric = th.get("subperiod_win_metric", "sharpe")
    for sp in criteria["sub_periods"]:
        mask = (p_ret.index >= pd.Timestamp(sp["start"])) & (p_ret.index <= pd.Timestamp(sp["end"]))
        if mask.sum() < 40:
            sub_results.append({"label": sp["label"], "win": False, "insufficient": True})
            continue
        ps = summarize_returns(p_ret.loc[mask], rf.loc[mask] if rf is not None else None)
        bs = summarize_returns(b_ret.loc[mask], rf.loc[mask] if rf is not None else None)
        won = (ps.sharpe > bs.sharpe) if win_metric == "sharpe" else (ps.cagr > bs.cagr)
        if won:
            sub_wins += 1
        sub_results.append({
            "label": sp["label"],
            "port_cagr": ps.cagr,
            "blend_cagr": bs.cagr,
            "port_sharpe": ps.sharpe,
            "blend_sharpe": bs.sharpe,
            "win": bool(won),
        })

    cagr_spread = p_sum.cagr - b_sum.cagr
    dd_diff = p_sum.max_drawdown - b_sum.max_drawdown  # >= 0 means shallower (better) drawdown

    checks = [
        {
            "criterion": "Net Sharpe vs matched blend",
            "threshold": f"> blend & boot >= {th['min_sharpe_bootstrap_prob']:.0%}",
            "value": f"{p_sum.sharpe:.2f} vs {b_sum.sharpe:.2f} (boot {boot_prob:.0%})",
            "passed": bool((p_sum.sharpe > b_sum.sharpe) and (boot_prob >= th["min_sharpe_bootstrap_prob"])),
        },
        {
            "criterion": "Net CAGR vs matched blend",
            "threshold": f">= +{th['min_net_cagr_spread']*100:.1f}%/yr",
            "value": f"{cagr_spread*100:+.2f}%/yr ({p_sum.cagr*100:.2f}% vs {b_sum.cagr*100:.2f}%)",
            "passed": bool(cagr_spread >= th["min_net_cagr_spread"]),
        },
        {
            "criterion": "Max drawdown vs blend",
            "threshold": "Not worse than blend",
            "value": f"{p_sum.max_drawdown*100:.1f}% vs {b_sum.max_drawdown*100:.1f}% ({dd_diff*100:+.1f}%)",
            "passed": bool(dd_diff >= -th.get("max_drawdown_tolerance", 0.0)),
        },
        {
            "criterion": "Random-null percentile (500 draws)",
            "threshold": f">= {th['min_random_null_percentile']:.0f}th pct",
            "value": (
                f"{null_sharpe_pct:.1f}th pct Sharpe ({null_cagr_pct:.1f}th CAGR)"
                if not np.isnan(null_sharpe_pct)
                else "N/A"
            ),
            "passed": bool(not np.isnan(null_sharpe_pct) and null_sharpe_pct >= th["min_random_null_percentile"]),
        },
        {
            "criterion": "Sub-period consistency",
            "threshold": f">= {th['min_subperiod_wins']} of {len(criteria['sub_periods'])} ({win_metric})",
            "value": f"{sub_wins} / {len(criteria['sub_periods'])}",
            "passed": bool(sub_wins >= th["min_subperiod_wins"]),
        },
        {
            "criterion": "Alpha t-stat (Newey-West HAC)",
            "threshold": f">= {th['min_newey_west_alpha_tstat']:.1f}",
            "value": f"t = {nw['t_stat']:.2f} (alpha {nw['alpha_ann']*100:+.2f}%/yr, L={nw['lags']})",
            "passed": bool(nw["t_stat"] >= th["min_newey_west_alpha_tstat"]),
        },
    ]

    all_passed = all(c["passed"] for c in checks)

    # Classify outcome according to pre-registered decision matrix
    if all_passed:
        verdict = "PASS — Stock selection earns its keep; launch with OOS evidence & live paper track."
    elif not np.isnan(null_sharpe_pct) and null_sharpe_pct < 55.0:
        verdict = "FAIL (LOSES TO RANDOM NULL) — ML picks add nothing beyond rules; ship low-cost ETF core."
    elif (p_sum.sharpe > b_sum.sharpe or p_sum.max_drawdown > b_sum.max_drawdown) and cagr_spread < th["min_net_cagr_spread"]:
        verdict = "RISK-REDUCTION PRODUCT — Beats blend on risk/drawdown, not net CAGR; position as smoother ride."
    else:
        verdict = "FAIL (TRAILS MATCHED BLEND) — Ship ETF core + optional 10-20% experimental satellite."

    return {
        "profile": profile_name,
        "date_range": f"{p_ret.index[0].date()} -> {p_ret.index[-1].date()}",
        "portfolio": p_sum.__dict__,
        "matched_blend": b_sum.__dict__,
        "allocation_etf": {"ticker": etf_name, **(etf_sum.__dict__ if etf_sum else {})},
        "newey_west": nw,
        "bootstrap_sharpe_prob": boot_prob,
        "random_null": {
            "n_draws": int(len(null_sh)),
            "sharpe_percentile": null_sharpe_pct,
            "cagr_percentile": null_cagr_pct,
            "null_median_sharpe": float(np.median(null_sh)) if len(null_sh) else None,
            "null_median_cagr": float(np.median(null_cg)) if len(null_cg) else None,
        },
        "sub_periods": sub_results,
        "checks": checks,
        "passed_all": all_passed,
        "verdict": verdict,
    }


def format_verdict_report(
    results: List[Dict],
    criteria_path: str | Path,
) -> str:
    lines: List[str] = []
    criteria_hash = hash_json_file(criteria_path)
    lines.append("=" * 94)
    lines.append(f"OUT-OF-SAMPLE WALK-FORWARD VERDICT REPORT  |  criteria sha256={criteria_hash}")
    lines.append("=" * 94)

    for res in results:
        p = res["portfolio"]
        b = res["matched_blend"]
        etf = res["allocation_etf"]

        lines.append(f"\n[{res['profile'].upper()}]  Window: {res['date_range']}")
        lines.append("-" * 94)
        lines.append(
            f"  {'Series':<24} {'Net CAGR':>10} {'Vol':>8} {'Sharpe':>8} {'Max DD':>9} {'Worst 12M':>11}"
        )
        lines.append(
            f"  {'Your Portfolio':<24} {p['cagr']*100:>9.2f}% {p['annual_vol']*100:>7.2f}% "
            f"{p['sharpe']:>8.2f} {p['max_drawdown']*100:>8.1f}% {p['worst_12m_return']*100:>10.1f}%"
        )
        lines.append(
            f"  {'Matched Passive Blend':<24} {b['cagr']*100:>9.2f}% {b['annual_vol']*100:>7.2f}% "
            f"{b['sharpe']:>8.2f} {b['max_drawdown']*100:>8.1f}% {b['worst_12m_return']*100:>10.1f}%"
        )
        if "cagr" in etf:
            lines.append(
                f"  {etf['ticker'] + ' (Buyable ETF)':<24} {etf['cagr']*100:>9.2f}% {etf['annual_vol']*100:>7.2f}% "
                f"{etf['sharpe']:>8.2f} {etf['max_drawdown']*100:>8.1f}% {etf['worst_12m_return']*100:>10.1f}%"
            )

        lines.append("")
        lines.append(f"  {'Criterion':<36} {'Threshold':<24} {'Observed':<26} {'Status'}")
        lines.append("  " + "-" * 90)
        for c in res["checks"]:
            status = "PASS" if c["passed"] else "FAIL"
            lines.append(
                f"  {c['criterion']:<36} {c['threshold']:<24} {c['value']:<26} {status}"
            )

        lines.append("\n  Sub-Periods:")
        for sp in res["sub_periods"]:
            if sp.get("insufficient"):
                lines.append(f"    {sp['label']}: insufficient data")
            else:
                tag = "WIN " if sp["win"] else "LOSS"
                lines.append(
                    f"    {sp['label']} [{tag}]  "
                    f"CAGR {sp['port_cagr']*100:5.1f}% vs {sp['blend_cagr']*100:5.1f}%  |  "
                    f"Sharpe {sp['port_sharpe']:4.2f} vs {sp['blend_sharpe']:4.2f}"
                )

        lines.append(f"\n  >>> VERDICT: {res['verdict']}")

    lines.append("\n" + "=" * 94)
    return "\n".join(lines)