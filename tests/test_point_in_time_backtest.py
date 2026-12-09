#!/usr/bin/env python3
"""Regression test: backtest fundamentals must be filed by the rebalance date."""

import pandas as pd
import pytest
from run_backtest import select_latest_fundamentals


def test_select_latest_fundamentals_pit():
    df = pd.DataFrame({
        'ticker': ['AAA', 'AAA', 'BBB'],
        'quarter_end': pd.to_datetime(['2024-03-31', '2024-06-30', '2024-06-30']),
        'available_date': pd.to_datetime(['2024-05-01', '2024-08-05', '2024-04-20']),
        'revenue': [1.0, 2.0, 3.0],
    })
    as_of = pd.Timestamp('2024-06-30 23:59:59.999')

    history, latest = select_latest_fundamentals(df, as_of)
    latest = latest.set_index('ticker')

    # AAA's Q2 filing (Aug 5) was not public on Jun 30; Q1 (May 1) must be used.
    assert latest.loc['AAA', 'revenue'] == 1.0, latest.loc['AAA', 'revenue']
    assert latest.loc['BBB', 'revenue'] == 3.0, latest.loc['BBB', 'revenue']
    assert len(history) == 2, len(history)

    # Default: missing available_date must raise ValueError (no silent look-ahead).
    legacy_df = df.drop(columns='available_date')
    with pytest.raises(ValueError, match="available_date"):
        select_latest_fundamentals(legacy_df, as_of)

    # Explicit opt-in: warns and falls back to quarter_end.
    with pytest.warns(UserWarning, match="quarter_end"):
        _, latest_legacy = select_latest_fundamentals(
            legacy_df, as_of, allow_quarter_end_fallback=True
        )
    assert latest_legacy.set_index('ticker').loc['AAA', 'revenue'] == 2.0

    print('point-in-time fundamental selection OK')


if __name__ == '__main__':
    test_select_latest_fundamentals_pit()
    print('point-in-time fundamental selection OK')