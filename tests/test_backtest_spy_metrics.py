"""Regression test: calculate_real_backtest must compute real SPY volatility and max drawdown."""

import numpy as np
import pandas as pd
from gui.core.backtest import calculate_real_backtest


def test_spy_volatility_and_max_drawdown_are_computed():
    dates = pd.bdate_range("2024-01-02", periods=60)

    # Smooth upward stocks (low vol, ~0% drawdown)
    stock_a = 100.0 * (1.001 ** np.arange(len(dates)))
    stock_b = 50.0 * (1.0015 ** np.arange(len(dates)))
    daily_prices = pd.concat([
        pd.DataFrame({"date": dates, "ticker": "AAA", "adj_close": stock_a}),
        pd.DataFrame({"date": dates, "ticker": "BBB", "adj_close": stock_b}),
    ], ignore_index=True)

    # SPY drops 10% mid-window, then partially recovers (real max drawdown = -10%, not -25%)
    spy_vals = np.full(len(dates), 400.0)
    spy_vals[20:30] = 360.0  # -10% drawdown
    spy_vals[30:] = 380.0
    spy_daily = pd.DataFrame({"date": dates, "ticker": "SPY", "adj_close": spy_vals})

    portfolio = {
        "cash_weight": 0.0,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": 50.0},
            {"ticker": "BBB", "type": "Equity", "weight_pct": 50.0},
        ],
    }

    res = calculate_real_backtest(
        portfolio=portfolio,
        daily_prices=daily_prices,
        spy_daily=spy_daily,
        start_date="2024-01-02",
    )

    assert "spy_annual_volatility" in res
    assert "spy_max_drawdown" in res
    assert res["spy_annual_volatility"] > res["annual_volatility"]
    assert np.isclose(res["spy_max_drawdown"], -0.10, atol=1e-6)