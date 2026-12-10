"""
Symmetric Multi-Tier Monte Carlo Engine (Zero Streamlit).

Applies identical Bayesian shrinkage and a symmetric scenario band to the
portfolio, matched policy benchmark, and S&P 500 so all comparisons and beat
probabilities are strictly apples-to-apples across Conservative, Base, and
Optimistic tiers.
"""

from typing import Dict, List, Optional
import numpy as np

MARKET_PRIOR = 0.10
RISK_FREE_RATE = 0.04
STUDENT_T_DF = 5

STRESS_SCENARIOS = {
    "2008_gfc": {
        "name": "2008 Financial Crisis",
        "description": "37% crash in year 1, slow recovery over 3+ years",
        "year1_return": -0.37,
        "year1_vol": 0.40,
        "recovery_return": 0.07,
        "recovery_vol": 0.18,
    },
    "2020_covid": {
        "name": "COVID-19 Crash (2020)",
        "description": "34% crash with V-shaped recovery within months",
        "year1_return": -0.34,
        "year1_vol": 0.45,
        "recovery_return": 0.12,
        "recovery_vol": 0.16,
    },
    "2000_dotcom": {
        "name": "Dot-com Crash (2000-2002)",
        "description": "49% crash in year 1, followed by gradual recovery",
        "year1_return": -0.49,
        "year1_vol": 0.35,
        "recovery_return": 0.06,
        "recovery_vol": 0.17,
    },
    "2022_inflation": {
        "name": "2022 Inflation Crisis",
        "description": "19% decline due to Fed rate hikes, steady recovery",
        "year1_return": -0.19,
        "year1_vol": 0.24,
        "recovery_return": 0.09,
        "recovery_vol": 0.15,
    },
}


def compute_tier_returns(
    realized_return: float,
    n_months: int = 24,
    prior_return: float = MARKET_PRIOR,
) -> Dict[str, float]:
    """
    Compute Conservative, Base, and Optimistic annualized return assumptions
    using identical Bayesian shrinkage for any asset or benchmark.

    Conservative and Optimistic sit one symmetric band below and above the
    Base estimate; the band is 25% of the absolute distance between Base and
    the risk-free rate, so the tiers stay ordered for any realized return.
    """
    # Credibility weight scales smoothly with sample length (capped at 0.70)
    w = min(max(n_months, 1) / (max(n_months, 1) + 36.0), 0.70)
    base = float(np.clip(w * realized_return + (1.0 - w) * prior_return, -0.05, 0.22))
    spread = 0.25 * abs(base - RISK_FREE_RATE)
    conservative = float(np.clip(base - spread, -0.05, 0.18))
    optimistic = float(np.clip(base + spread, -0.05, 0.25))
    return {
        "conservative": conservative,
        "base": base,
        "optimistic": optimistic,
    }


def _simulate_monthly_paths(
    initial_capital: float,
    annual_return: float,
    annual_vol: float,
    max_years: int,
    n_simulations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate Student-t (df=5) fat-tailed monthly geometric paths. Shape: (n_sims, max_years * 12)."""
    n_steps = max_years * 12
    dt = 1.0 / 12.0
    vol = max(float(annual_vol), 0.01)
    drift = (annual_return - 0.5 * vol * vol) * dt
    t_scale = np.sqrt((STUDENT_T_DF - 2.0) / STUDENT_T_DF)
    shocks = rng.standard_t(df=STUDENT_T_DF, size=(n_simulations, n_steps)) * t_scale
    log_rets = drift + vol * np.sqrt(dt) * shocks
    cum_log = np.cumsum(log_rets, axis=1)
    return initial_capital * np.exp(cum_log)


def _summarize_paths(
    paths: np.ndarray,
    time_horizons: List[int],
    include_all_values: bool = True,
) -> Dict[int, Dict]:
    percentiles: Dict[int, Dict] = {}
    for yr in time_horizons:
        col = yr * 12 - 1
        vals = paths[:, col]
        entry = {
            "p10": float(np.percentile(vals, 10)),
            "p25": float(np.percentile(vals, 25)),
            "p50": float(np.percentile(vals, 50)),
            "p75": float(np.percentile(vals, 75)),
            "p90": float(np.percentile(vals, 90)),
            "mean": float(np.mean(vals)),
        }
        if include_all_values:
            entry["all_values"] = vals
        percentiles[yr] = entry
    return percentiles


def _compute_var_from_values(
    vals: np.ndarray,
    initial_capital: float,
    confidence_level: float = 0.95,
) -> Dict[str, float]:
    alpha = (1.0 - confidence_level) * 100.0
    cutoff = float(np.percentile(vals, alpha))
    tail = vals[vals <= cutoff]
    cvar_val = float(np.mean(tail)) if len(tail) > 0 else cutoff
    return {
        "var_dollar": cutoff - initial_capital,
        "var_pct": (cutoff / initial_capital) - 1.0,
        "cvar_dollar": cvar_val - initial_capital,
        "cvar_pct": (cvar_val / initial_capital) - 1.0,
    }


def _simulate_stress_scenarios(
    initial_capital: float,
    time_horizons: List[int],
    n_simulations: int,
    rng: np.random.Generator,
) -> Dict[str, Dict]:
    max_years = max(time_horizons)
    stress_out: Dict[str, Dict] = {}
    for key, sc in STRESS_SCENARIOS.items():
        yr1_paths = _simulate_monthly_paths(
            initial_capital, sc["year1_return"], sc["year1_vol"], 1, n_simulations, rng
        )
        end_yr1 = yr1_paths[:, -1:]
        if max_years > 1:
            rem_paths = _simulate_monthly_paths(
                1.0, sc["recovery_return"], sc["recovery_vol"], max_years - 1, n_simulations, rng
            )
            full_paths = np.concatenate([yr1_paths, end_yr1 * rem_paths], axis=1)
        else:
            full_paths = yr1_paths

        stress_out[key] = {
            "name": sc["name"],
            "description": sc["description"],
            "annual_return": sc["year1_return"],
            "volatility": sc["year1_vol"],
            "percentiles": _summarize_paths(full_paths, time_horizons, include_all_values=False),
        }
    return stress_out


def calculate_var(
    mc_result: Dict,
    horizon: int = 10,
    confidence_level: float = 0.95,
) -> Dict[str, float]:
    """Compute horizon VaR / CVaR from a `run_monte_carlo` result."""
    initial_capital = float(mc_result.get("initial_capital", 100_000.0))
    pcts = mc_result.get("actual", {}).get("percentiles", {})
    entry = pcts.get(horizon) or pcts.get(str(horizon)) or {}
    if "all_values" in entry:
        return _compute_var_from_values(entry["all_values"], initial_capital, confidence_level)
    p10 = float(entry.get("p10", initial_capital))
    return {
        "var_dollar": p10 - initial_capital,
        "var_pct": (p10 / initial_capital) - 1.0,
        "cvar_dollar": p10 - initial_capital,
        "cvar_pct": (p10 / initial_capital) - 1.0,
    }


def run_monte_carlo(
    initial_capital: float,
    annual_return: float,
    annual_vol: float,
    spy_return: float = 0.10,
    spy_vol: float = 0.15,
    benchmark_return: Optional[float] = None,
    benchmark_vol: Optional[float] = None,
    benchmark_label: str = "Matched Benchmark",
    n_simulations: int = 5000,
    time_horizons: Optional[List[int]] = None,
    n_months: int = 24,
    tier: str = "conservative",
    seed: int = 42,
) -> Dict:
    """Run a single symmetric tier simulation (backward-compatible entrypoint)."""
    horizons = time_horizons or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    max_years = max(horizons)
    rng = np.random.default_rng(seed)

    port_tiers = compute_tier_returns(annual_return, n_months=n_months, prior_return=MARKET_PRIOR)
    spy_tiers = compute_tier_returns(spy_return, n_months=n_months, prior_return=MARKET_PRIOR)
    bm_ret_input = benchmark_return if benchmark_return is not None else spy_return
    bm_vol_input = benchmark_vol if benchmark_vol is not None else spy_vol
    bm_tiers = compute_tier_returns(bm_ret_input, n_months=n_months, prior_return=MARKET_PRIOR)

    t_key = tier if tier in port_tiers else "conservative"
    port_mu = port_tiers[t_key]
    spy_mu = spy_tiers[t_key]
    bm_mu = bm_tiers[t_key]

    port_paths = _simulate_monthly_paths(initial_capital, port_mu, annual_vol, max_years, n_simulations, rng)
    spy_paths = _simulate_monthly_paths(initial_capital, spy_mu, spy_vol, max_years, n_simulations, rng)
    bm_paths = _simulate_monthly_paths(initial_capital, bm_mu, bm_vol_input, max_years, n_simulations, rng)

    final_col = max_years * 12 - 1
    beat_spy_prob = float(np.mean(port_paths[:, final_col] > spy_paths[:, final_col]))
    beat_bm_prob = float(np.mean(port_paths[:, final_col] > bm_paths[:, final_col]))

    return {
        "initial_capital": float(initial_capital),
        "tier": t_key,
        "assumed_returns": {
            "portfolio": round(port_mu, 4),
            "benchmark": round(bm_mu, 4),
            "spy": round(spy_mu, 4),
        },
        "benchmark_label": benchmark_label,
        "beat_spy_prob": round(beat_spy_prob, 4),
        "beat_benchmark_prob": round(beat_bm_prob, 4),
        "actual": {"percentiles": _summarize_paths(port_paths, horizons, include_all_values=True)},
        "benchmark_baseline": {"percentiles": _summarize_paths(bm_paths, horizons, include_all_values=False)},
        "spy_baseline": {"percentiles": _summarize_paths(spy_paths, horizons, include_all_values=False)},
        "stress": _simulate_stress_scenarios(initial_capital, horizons, n_simulations, rng),
    }


def run_all_tiers_monte_carlo(
    initial_capital: float,
    annual_return: float,
    annual_vol: float,
    spy_return: float = 0.10,
    spy_vol: float = 0.15,
    benchmark_return: Optional[float] = None,
    benchmark_vol: Optional[float] = None,
    benchmark_label: str = "Matched Benchmark",
    n_simulations: int = 5000,
    time_horizons: Optional[List[int]] = None,
    n_months: int = 24,
    default_tier: str = "base",
    seed: int = 42,
) -> Dict:
    """Precompute Conservative, Base, and Optimistic tiers with symmetric shrinkage."""
    horizons = time_horizons or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    rng_stress = np.random.default_rng(seed + 999)
    shared_stress = _simulate_stress_scenarios(initial_capital, horizons, n_simulations, rng_stress)

    tiers_out: Dict[str, Dict] = {}
    for idx, t_key in enumerate(("conservative", "base", "optimistic")):
        res = run_monte_carlo(
            initial_capital=initial_capital,
            annual_return=annual_return,
            annual_vol=annual_vol,
            spy_return=spy_return,
            spy_vol=spy_vol,
            benchmark_return=benchmark_return,
            benchmark_vol=benchmark_vol,
            benchmark_label=benchmark_label,
            n_simulations=n_simulations,
            time_horizons=horizons,
            n_months=n_months,
            tier=t_key,
            seed=seed + idx,
        )
        var_95 = calculate_var(res, horizon=max(horizons), confidence_level=0.95)
        var_99 = calculate_var(res, horizon=max(horizons), confidence_level=0.99)
        # Strip raw path arrays for compact JSON
        tiers_out[t_key] = {
            "assumed_returns": res["assumed_returns"],
            "beat_spy_prob": res["beat_spy_prob"],
            "beat_benchmark_prob": res["beat_benchmark_prob"],
            "var_95": var_95,
            "var_99": var_99,
            "actual": {
                "percentiles": {
                    str(k): {pk: pv for pk, pv in v.items() if pk != "all_values"}
                    for k, v in res["actual"]["percentiles"].items()
                }
            },
            "benchmark_baseline": {
                "percentiles": {str(k): v for k, v in res["benchmark_baseline"]["percentiles"].items()}
            },
            "spy_baseline": {
                "percentiles": {str(k): v for k, v in res["spy_baseline"]["percentiles"].items()}
            },
        }

    active = tiers_out.get(default_tier, tiers_out["base"])
    return {
        "initial_capital": float(initial_capital),
        "benchmark_label": benchmark_label,
        "tiers": tiers_out,
        # Top-level fields for backward compatibility with existing tests
        "actual": active["actual"],
        "benchmark_baseline": active["benchmark_baseline"],
        "spy_baseline": active["spy_baseline"],
        "var_95": active["var_95"],
        "var_99": active["var_99"],
        "stress": {
            sk: {
                **sv,
                "percentiles": {str(k): v for k, v in sv["percentiles"].items()},
            }
            for sk, sv in shared_stress.items()
        },
    }