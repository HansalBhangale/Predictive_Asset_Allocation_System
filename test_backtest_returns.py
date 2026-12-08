#!/usr/bin/env python3
"""Regression tests for backtest portfolio returns and matured 1-year windows."""

import numpy as np
import pandas as pd

from run_backtest import (
    compute_1y_forward_returns,
    compute_spy_returns,
    total_portfolio_return,
)


def _prices(tickers=('AAA', 'SPY')):
    dates = pd.bdate_range('2023-01-02', '2024-04-15')
    frames = []
    for ticker in tickers:
        frames.append(pd.DataFrame({
            'ticker': ticker,
            'date': dates,
            'adj_close': np.where(dates < pd.Timestamp('2023-12-31'), 100.0, 110.0),
        }))
    return pd.concat(frames, ignore_index=True)


def test_total_return_includes_cash():
    # Conservative: 55% equity sleeve earning 12.13%, 45% cash earning 3%.
    total = total_portfolio_return(0.55, 0.1213, 0.03)
    assert np.isclose(total, 0.080215), total
    assert total < 0.1213


def test_partial_one_year_windows_are_dropped():
    out = compute_1y_forward_returns(_prices(['AAA']))
    quarters = pd.to_datetime(out['quarter_end']).dt.to_period('Q').astype(str).tolist()
    # Only 2023Q1 matures (2024-03-31); later quarters have no full year of data.
    assert quarters == ['2023Q1'], quarters
    assert np.isclose(out.iloc[0]['fwd_return_1y'], 0.10)


def test_spy_partial_one_year_windows_are_dropped():
    spy = _prices()[_prices()['ticker'] == 'SPY']
    out = compute_spy_returns(spy)
    quarters = pd.to_datetime(out['quarter_end']).dt.to_period('Q').astype(str).tolist()
    assert quarters == ['2023Q1'], quarters
    assert np.isclose(out.iloc[0]['spy_return_1y'], 0.10)


if __name__ == '__main__':
    test_total_return_includes_cash()
    test_partial_one_year_windows_are_dropped()
    test_spy_partial_one_year_windows_are_dropped()
    print('backtest total returns and matured windows OK')
