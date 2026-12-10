"""Regression tests: the dynamic regime overlay must preserve the strategic cash sleeve."""

import numpy as np
import pandas as pd

from services.backtest_service import calculate_real_backtest


def _synthetic_prices():
    dates = pd.bdate_range("2024-01-02", periods=320)

    daily_prices = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": "AAA",
                    "adj_close": 100.0 * (1.0008 ** np.arange(len(dates))),
                }
            ),
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": "BBB",
                    "adj_close": 50.0 * (1.0006 ** np.arange(len(dates))),
                }
            ),
        ],
        ignore_index=True,
    )

    # SPY trends up, then spends a sustained block below its 200-day SMA.
    rally = 100.0 * (1.001 ** np.arange(260))
    selloff = np.linspace(rally[-1] * 0.75, rally[-1] * 0.70, 60)
    spy_daily = pd.DataFrame(
        {
            "date": dates,
            "ticker": "SPY",
            "adj_close": np.concatenate([rally, selloff]),
        }
    )
    return daily_prices, spy_daily


def _portfolio(cash_weight: float):
    stock_weight = (100.0 - cash_weight) / 2.0
    return {
        "cash_weight": cash_weight,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": stock_weight},
            {"ticker": "BBB", "type": "Equity", "weight_pct": stock_weight},
        ],
    }


def test_dynamic_regime_preserves_strategic_cash():
    daily_prices, spy_daily = _synthetic_prices()
    full_risk = _portfolio(cash_weight=0.0)
    half_cash = _portfolio(cash_weight=50.0)

    full = calculate_real_backtest(
        full_risk,
        daily_prices,
        spy_daily,
        start_date="2024-04-01",
        use_dynamic_regime=True,
    )
    half = calculate_real_backtest(
        half_cash,
        daily_prices,
        spy_daily,
        start_date="2024-04-01",
        use_dynamic_regime=True,
    )

    # A half-cash portfolio must not be quietly levered back to 100% risk.
    assert half["regime_risk_off_pct"] > 0.0
    assert half["annual_return"] < full["annual_return"] - 0.02
    assert half["cash_weight"] > 45.0
    assert half["benchmark_weights"]["cash"] > 0.45


def test_static_mode_still_reports_the_input_cash_weight():
    daily_prices, spy_daily = _synthetic_prices()
    result = calculate_real_backtest(
        _portfolio(cash_weight=50.0),
        daily_prices,
        spy_daily,
        start_date="2024-04-01",
        use_dynamic_regime=False,
    )

    assert np.isclose(result["cash_weight"], 50.0)
    assert np.isclose(result["benchmark_weights"]["cash"], 0.50)
