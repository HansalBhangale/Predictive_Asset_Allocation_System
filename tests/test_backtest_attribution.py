import numpy as np
import pandas as pd
import pytest

from services.backtest_service import apply_equity_target, calculate_real_backtest


def _prices(periods: int = 320):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    frames = []
    for ticker, drift in (("AAA", 0.0008), ("BBB", 0.0005)):
        frames.append(pd.DataFrame({
            "date": dates,
            "ticker": ticker,
            "adj_close": 100.0 * (1.0 + drift) ** np.arange(len(dates)),
        }))
    spy = pd.DataFrame({
        "date": dates,
        "ticker": "SPY",
        "adj_close": 100.0 * (1.0006 ** np.arange(len(dates))),
    })
    return pd.concat(frames, ignore_index=True), spy


def _portfolio(cash_pct: float = 20.0):
    stock = (100.0 - cash_pct) / 2.0
    return {
        "cash_weight": cash_pct,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": stock},
            {"ticker": "BBB", "type": "Equity", "weight_pct": stock},
        ],
    }


def test_attribution_contributions_sum_to_gross_return():
    daily_prices, spy = _prices()
    bt = calculate_real_backtest(_portfolio(), daily_prices, spy, start_date="2024-01-02")

    total = (
        bt["equity_contribution_annual"]
        + bt["bond_contribution_annual"]
        + bt["cash_contribution_annual"]
    )
    assert total == pytest.approx(bt["annual_return_gross"], abs=1e-9)
    assert bt["equity_sleeve_weight"] == pytest.approx(0.8)
    assert bt["cash_sleeve_weight"] == pytest.approx(0.2)
    assert np.isfinite(bt["equity_sleeve_return"])
    assert np.isfinite(bt["cash_sleeve_return"])
    assert len(bt["daily_returns"]) == bt["n_periods"]


def test_dynamic_attribution_preserves_cash_and_sums_to_gross():
    daily_prices, spy = _prices()
    dates = spy["date"]
    crash = np.linspace(100.0, 40.0, len(dates))
    spy = spy.assign(adj_close=crash)

    bt = calculate_real_backtest(
        _portfolio(cash_pct=20.0),
        daily_prices,
        spy,
        start_date="2024-01-02",
        use_dynamic_regime=True,
        risk_off_exposure=0.75,
    )

    total = (
        bt["equity_contribution_annual"]
        + bt["bond_contribution_annual"]
        + bt["cash_contribution_annual"]
    )
    assert total == pytest.approx(bt["annual_return_gross"], abs=1e-9)
    assert bt["equity_sleeve_weight"] < 0.8
    assert bt["equity_sleeve_weight"] + bt["bond_sleeve_weight"] + bt["cash_sleeve_weight"] == pytest.approx(1.0)
    assert bt["cash_sleeve_weight"] > 0.2


def test_end_date_truncates_the_window():
    daily_prices, spy = _prices()
    bt = calculate_real_backtest(
        _portfolio(),
        daily_prices,
        spy,
        start_date="2024-01-02",
        end_date="2024-06-28",
    )
    assert bt["end_date"] <= "2024-06-28"
    assert bt["n_periods"] < 320


def test_min_periods_keeps_short_segments():
    daily_prices, spy = _prices()
    short = calculate_real_backtest(
        _portfolio(),
        daily_prices,
        spy,
        start_date="2024-01-02",
        end_date="2024-01-16",
        min_periods=2,
    )
    assert short["n_periods"] > 0
    assert short["end_date"] == "2024-01-16"

    legacy = calculate_real_backtest(
        _portfolio(),
        daily_prices,
        spy,
        start_date="2024-01-02",
        end_date="2024-01-16",
    )
    assert legacy["n_periods"] == 0


def test_equity_target_spends_cash_before_bonds():
    portfolio = {
        "cash_weight": 10.0,
        "equity_weight": 60.0,
        "bond_weight": 30.0,
        "equity_amount": 60000.0,
        "bond_amount": 30000.0,
        "cash_amount": 10000.0,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": 30.0, "capital_allocated": 30000.0},
            {"ticker": "BBB", "type": "Equity", "weight_pct": 30.0, "capital_allocated": 30000.0},
            {"ticker": "AGG", "type": "Bond", "weight_pct": 30.0, "capital_allocated": 30000.0},
        ],
    }

    raised = apply_equity_target(portfolio, 80.0)
    assert raised["equity_weight"] == pytest.approx(80.0)
    assert raised["bond_weight"] == pytest.approx(20.0)
    assert raised["cash_weight"] == pytest.approx(0.0)
    assert sum(a["weight_pct"] for a in raised["allocations"]) == pytest.approx(100.0)

    lowered = apply_equity_target(portfolio, 40.0)
    assert lowered["equity_weight"] == pytest.approx(40.0)
    assert lowered["bond_weight"] == pytest.approx(30.0)
    assert lowered["cash_weight"] == pytest.approx(30.0)

    assert portfolio["equity_weight"] == 60.0  # input not mutated


def test_equity_target_leaves_zero_equity_portfolio_unchanged():
    portfolio = {
        "cash_weight": 50.0,
        "allocations": [
            {"ticker": "AGG", "type": "Bond", "weight_pct": 50.0, "capital_allocated": 50000.0},
        ],
    }
    out = apply_equity_target(portfolio, 80.0)
    assert out == portfolio
