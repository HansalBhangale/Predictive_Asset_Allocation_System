import numpy as np
import pandas as pd
import pytest

from services.pit_backtest_service import (
    latest_as_of,
    rebalance_dates,
    run_point_in_time_backtest,
    stitch_segments,
)


def test_latest_as_of_ignores_future_rows_and_keeps_latest():
    df = pd.DataFrame({
        "ticker": ["A", "A", "A", "B"],
        "available_date": ["2024-01-01", "2024-06-01", "2024-03-01", "2024-02-01"],
        "value": [1, 2, 3, 4],
    })
    out = latest_as_of(df, "2024-03-15", "available_date")
    assert set(out["ticker"]) == {"A", "B"}
    assert out.loc[out["ticker"] == "A", "value"].item() == 3
    assert out.loc[out["ticker"] == "B", "value"].item() == 4


def test_rebalance_dates_use_last_trading_day_of_each_quarter():
    dates = pd.bdate_range("2024-01-01", "2024-12-31")
    prices = pd.DataFrame({"date": dates, "ticker": "AAA", "adj_close": 1.0})
    out = rebalance_dates(prices, "2024-01-01", "2024-12-31")

    assert out[0] == dates[0]
    q1_end = dates[dates < pd.Timestamp("2024-04-01")][-1]
    assert out[1] == q1_end
    assert dates[-1] not in out[1:]


def _segment(index, ret, bm, spy, cost=0.002):
    return {
        "daily_returns": pd.Series(ret, index=index),
        "daily_benchmark_returns": pd.Series(bm, index=index),
        "daily_spy_returns": pd.Series(spy, index=index),
        "cost_drag_annualised": cost,
        "n_periods": len(index),
        "benchmark_weights": {"equity": 0.6, "bond": 0.3, "cash": 0.1},
        "cash_weight": 10.0,
        "bonds_included": True,
        "n_stocks": 5,
        "n_bonds": 2,
        "dynamic_regime_applied": True,
        "regime_risk_off_pct": 0.0,
    }


def test_stitch_segments_compounds_and_skips_empty():
    idx1 = pd.bdate_range("2024-01-02", periods=3)
    idx2 = pd.bdate_range("2024-01-05", periods=2)
    out = stitch_segments(
        [
            _segment(idx1, [0.01, 0.02, -0.01], [0.005, 0.004, -0.002], [0.006, 0.005, -0.001]),
            {},
            _segment(idx2, [0.03, 0.01], [0.002, 0.002], [0.003, 0.003]),
        ],
        ["2024-01-02", "2024-01-05"],
    )

    assert out["n_periods"] == 5
    expected = (1.01 * 1.02 * 0.99 * 1.03 * 1.01)
    assert out["cumulative_portfolio"].iloc[-1] == pytest.approx(expected, rel=1e-9)
    assert np.isfinite(out["annual_return"])
    assert out["benchmark_weights"]["equity"] == pytest.approx(0.6)
    assert out["mode"] == "point_in_time"


def test_run_returns_empty_without_two_rebalances():
    class FakeRegistry:
        is_loaded = True
        daily_prices = pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=10),
            "ticker": "AAA",
            "adj_close": 1.0,
        })

    out = run_point_in_time_backtest(50, 100_000, "2024-01-01", reg=FakeRegistry())
    assert out["n_periods"] == 0


def test_run_keeps_short_final_segment(monkeypatch):
    import services.pit_backtest_service as pit

    dates = pd.bdate_range("2024-01-01", "2024-04-10")
    prices = pd.concat(
        [
            pd.DataFrame({
                "date": dates,
                "ticker": ticker,
                "adj_close": 100.0 * (1.0 + drift) ** np.arange(len(dates)),
            })
            for ticker, drift in (("AAA", 0.0005), ("BBB", 0.0003))
        ],
        ignore_index=True,
    )
    spy = pd.DataFrame({
        "date": dates,
        "ticker": "SPY",
        "adj_close": 100.0 * (1.0004 ** np.arange(len(dates))),
    })

    class FakeRegistry:
        is_loaded = True
        daily_prices = prices
        spy_daily = spy

    def fake_build(**kwargs):
        return {
            "cash_weight": 0.0,
            "equity_weight": 100.0,
            "bond_weight": 0.0,
            "allocations": [
                {"ticker": "AAA", "type": "Equity", "weight_pct": 50.0},
                {"ticker": "BBB", "type": "Equity", "weight_pct": 50.0},
            ],
        }

    monkeypatch.setattr(pit, "build_investor_portfolio_as_of", fake_build)

    out = run_point_in_time_backtest(
        50, 100_000, "2024-01-02", end_date="2024-04-05", reg=FakeRegistry()
    )

    expected = int(
        ((dates > pd.Timestamp("2024-01-02")) & (dates <= pd.Timestamp("2024-04-05"))).sum()
    )
    assert out["end_date"] == "2024-04-05"
    assert out["n_periods"] == expected
