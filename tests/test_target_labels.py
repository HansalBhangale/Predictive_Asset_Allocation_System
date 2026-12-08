#!/usr/bin/env python3
"""Regression tests for quarter-end-anchored fundamental labels."""

import numpy as np
import pandas as pd

from sp500_pipeline.target_generator import compute_targets
from sp500_ml.evaluation import winsorize_target_returns


def _daily(tickers, start, end, price_fn):
    dates = pd.bdate_range(start, end)
    rows = []
    for ticker in tickers:
        for d in dates:
            px = price_fn(ticker, d)
            rows.append({'ticker': ticker, 'date': d, 'Close': px, 'Adj Close': px})
    return pd.DataFrame(rows)


def test_quarter_end_label_and_drops():
    def price(ticker, d):
        if ticker == 'SPY':
            if d >= pd.Timestamp('2025-06-30'):
                return 110.0
            return 100.0
        if d >= pd.Timestamp('2025-06-30'):
            return 180.0
        if d >= pd.Timestamp('2024-08-05'):
            return 150.0
        if d >= pd.Timestamp('2024-07-01'):
            return 120.0
        return 100.0

    daily = _daily(
        ['OLD', 'LATE', 'NEW', 'SPY'], '2024-01-01', '2025-12-31', price
    )
    # NEW listed only in December 2024: drop its pre-listing quarter.
    daily = daily[~((daily['ticker'] == 'NEW') & (daily['date'] < pd.Timestamp('2024-12-02')))]

    fundamentals = pd.DataFrame({
        'ticker': ['OLD', 'LATE', 'NEW'],
        'quarter_end': pd.to_datetime(['2024-06-30', '2024-06-30', '2024-06-30']),
        'filing_date': pd.to_datetime(['2024-08-05', '2025-09-01', '2024-08-01']),
        'revenue': [1.0, 2.0, 3.0],
    })

    spy = daily[daily['ticker'] == 'SPY']
    out = compute_targets(fundamentals, daily[['ticker', 'date', 'Close', 'Adj Close']], spy)

    # Late filing and pre-listing rows are gone.
    assert set(out['ticker']) == {'OLD'}, out['ticker'].tolist()
    assert not out.duplicated(['ticker', 'quarter_end']).any()

    row = out.set_index('ticker').loc['OLD']
    # Entry at quarter-end price (120), not filing-date price (150).
    assert np.isclose(row['fwd_return_1y'], 180.0 / 120.0 - 1.0)
    assert np.isclose(row['excess_return_1y'], 0.5 - 0.1)
    # Valuation entry stays at the filing-date price.
    assert np.isclose(row['entry_price'], 150.0)

    print('quarter-end label anchoring OK')


def test_evaluation_winsorization():
    df = pd.DataFrame({
        'quarter_label': ['2024Q2'] * 100,
        'target': list(np.linspace(-0.2, 0.3, 99)) + [34.08],
    })
    clipped = winsorize_target_returns(df, 'target', 'quarter_label')
    assert clipped.max() < 1.0, clipped.max()
    assert clipped.max() == df['target'].quantile(0.99)
    print('evaluation winsorization OK')


if __name__ == '__main__':
    test_quarter_end_label_and_drops()
    test_evaluation_winsorization()
