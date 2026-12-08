import numpy as np
import pandas as pd
import pytest

import composite.portfolio_enhanced as pe


def _make_synthetic_prices(
    tickers: list[str],
    vols: dict[str, float],
    n_days: int = 120,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    data = {}
    for t in tickers:
        rets = rng.normal(0.0004, vols[t], size=n_days)
        data[t] = 100.0 * np.cumprod(1.0 + rets)
    return pd.DataFrame(data, index=dates)


def test_hrp_weights_sum_to_one_and_are_non_negative(monkeypatch):
    tickers = [f"STK{i}" for i in range(10)]
    vols = {t: 0.012 + 0.001 * i for i, t in enumerate(tickers)}
    prices = _make_synthetic_prices(tickers, vols)
    monkeypatch.setattr(pe, "_fetch_historical_prices", lambda tks, as_of_date=None: prices[tks])

    stocks_df = pd.DataFrame({
        "ticker": tickers,
        "final_score": np.linspace(0.45, 0.65, len(tickers)),
    })
    sector_map = {t: f"Sector_{i % 6}" for i, t in enumerate(tickers)}

    weights = pe._optimize_weights_enhanced(
        stocks_df,
        min_weight=0.02,
        max_weight=0.20,
        sector_map=sector_map,
        max_sector_weight=0.25,
    )

    assert weights is not None
    assert len(weights) == len(tickers)
    assert np.all(weights >= 0.0)
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_hrp_enforces_strict_stock_and_sector_caps(monkeypatch):
    """Concentrated low-vol/high-score tickers must never breach 20% stock or 25% sector caps."""
    tickers = ["LOW1", "LOW2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10"]
    vols = {
        "LOW1": 0.004,
        "LOW2": 0.005,
        "S3": 0.014,
        "S4": 0.015,
        "S5": 0.015,
        "S6": 0.016,
        "S7": 0.016,
        "S8": 0.017,
        "S9": 0.017,
        "S10": 0.018,
    }
    prices = _make_synthetic_prices(tickers, vols, seed=7)
    monkeypatch.setattr(pe, "_fetch_historical_prices", lambda tks, as_of_date=None: prices[tks])

    stocks_df = pd.DataFrame({
        "ticker": tickers,
        "final_score": [0.95, 0.90, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
    })
    # Put both dominant tickers in the same sector so unconstrained HRP-tilt breaches both caps
    sector_map = {
        "LOW1": "Tech",
        "LOW2": "Tech",
        "S3": "Health",
        "S4": "Health",
        "S5": "Fin",
        "S6": "Fin",
        "S7": "Energy",
        "S8": "Cons",
        "S9": "Ind",
        "S10": "Util",
    }

    weights = pe._optimize_weights_enhanced(
        stocks_df,
        min_weight=0.01,
        max_weight=0.20,
        sector_map=sector_map,
        max_sector_weight=0.25,
    )

    assert weights is not None
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert weights.max() <= 0.20 + 1e-6

    sector_totals: dict[str, float] = {}
    for w, t in zip(weights, tickers):
        s = sector_map[t]
        sector_totals[s] = sector_totals.get(s, 0.0) + float(w)
    assert max(sector_totals.values()) <= 0.25 + 1e-6


def test_hrp_drops_tiny_weights_below_min_weight(monkeypatch):
    tickers = ["CORE1", "CORE2", "CORE3", "CORE4", "CORE5", "CORE6", "NOISE"]
    vols = {
        "CORE1": 0.010,
        "CORE2": 0.010,
        "CORE3": 0.011,
        "CORE4": 0.011,
        "CORE5": 0.012,
        "CORE6": 0.012,
        "NOISE": 0.120,  # 10x vol -> HRP weight drops well below min_weight
    }
    prices = _make_synthetic_prices(tickers, vols, seed=99)
    monkeypatch.setattr(pe, "_fetch_historical_prices", lambda tks, as_of_date=None: prices[tks])

    stocks_df = pd.DataFrame({
        "ticker": tickers,
        "final_score": [0.60, 0.60, 0.60, 0.60, 0.60, 0.60, 0.05],
    })
    sector_map = {t: f"Sec_{i}" for i, t in enumerate(tickers)}

    weights = pe._optimize_weights_enhanced(
        stocks_df,
        min_weight=0.02,
        max_weight=0.25,
        sector_map=sector_map,
        max_sector_weight=0.30,
    )

    assert weights is not None
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert weights[-1] == 0.0