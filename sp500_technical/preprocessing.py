"""
Preprocessing for technical features.
Clips outliers, computes sector z-scores, merges with target variables.
"""

import pandas as pd
import numpy as np
from typing import List

from .config import (
    TECH_CLIP_BOUNDS, TECH_SECTOR_NORM_COLS, TECH_CROSS_SECTIONAL_COLS, ALL_TECH_FEATURES,
)


def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip extreme values for technical features.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with technical feature columns

    Returns
    -------
    pd.DataFrame
        DataFrame with clipped values
    """
    df = df.copy()

    for col, (lower, upper) in TECH_CLIP_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def compute_sector_zscores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute point-in-time z-scores within (sector, calendar quarter)."""
    df = df.copy()
    if 'sector' not in df.columns or 'quarter_end' not in df.columns:
        print("  WARNING: Missing 'sector' or 'quarter_end'. Skipping sector normalization.")
        return df

    df['_cal_q'] = pd.to_datetime(df['quarter_end']).dt.to_period('Q')

    for col in TECH_SECTOR_NORM_COLS:
        if col not in df.columns:
            continue
        zscore_col = f'{col}_sector_zscore'
        df[zscore_col] = df.groupby(['sector', '_cal_q'])[col].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8) if x.notna().sum() >= 3 else 0.0
        ).clip(-5, 5)

    return df.drop(columns=['_cal_q'])


def filter_to_calendar_quarter_ends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one observation per ticker per calendar quarter, with quarter_end
    snapped to the calendar quarter-end date.
    """
    if 'quarter_end' not in df.columns:
        return df

    df = df.copy()
    df = df.sort_values('quarter_end')
    cal_q = pd.to_datetime(df['quarter_end']).dt.to_period('Q')
    df['quarter_end'] = cal_q.dt.end_time.dt.normalize()

    subset = ['ticker', 'quarter_end'] if 'ticker' in df.columns else ['quarter_end']
    df = df.drop_duplicates(subset=subset, keep='last')
    return df.reset_index(drop=True)


def compute_cross_sectional_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add point-in-time cross-sectional percentile ranks (within quarter) and
    within-(quarter, sector) relative spreads (value minus sector median).
    """
    df = df.copy()
    if 'quarter_end' not in df.columns:
        return df

    cal_q = pd.to_datetime(df['quarter_end']).dt.to_period('Q')
    has_sector = 'sector' in df.columns

    for col in TECH_CROSS_SECTIONAL_COLS:
        if col not in df.columns:
            continue

        # Within-quarter cross-sectional percentile rank in [0, 1]
        pct_col = f'{col}_q_pctrank'
        df[pct_col] = df.groupby(cal_q)[col].rank(pct=True, method='average')

        # Within-(quarter, sector) spread vs sector median
        if has_sector:
            rel_col = f'{col}_sec_rel'
            sec_med = df.groupby([cal_q, 'sector'])[col].transform('median')
            df[rel_col] = (df[col] - sec_med).clip(-5.0, 5.0)

    return df


def merge_with_targets(
    tech_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    target_col: str = 'excess_return_1y',
    rank_col: str = 'excess_return_1y_rank',
) -> pd.DataFrame:
    """
    Merge technical features with forward-return targets.

    Parameters
    ----------
    tech_df : pd.DataFrame
        Technical features DataFrame with columns: ticker, quarter_end, year, quarter, [features]
    targets_df : pd.DataFrame
        Target DataFrame with columns: ticker, quarter_end, target_col, rank_col
    target_col : str
        Forward excess return column.
    rank_col : str
        Within-quarter rank column used for training.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with technical features and targets
    """
    required = ['ticker', 'quarter_end', target_col, rank_col]
    missing = [c for c in required if c not in targets_df.columns]
    if missing:
        raise ValueError(f"targets_df is missing required columns: {missing}")

    targets = targets_df[required].copy()

    # Ensure quarter_end is datetime in both DataFrames
    targets['quarter_end'] = pd.to_datetime(targets['quarter_end'])
    tech_df = tech_df.copy()
    tech_df['quarter_end'] = pd.to_datetime(tech_df['quarter_end'])

    # Merge on ticker + quarter_end
    merged = tech_df.merge(targets, on=['ticker', 'quarter_end'], how='inner')

    # Drop rows where target is NaN
    merged = merged.dropna(subset=[rank_col])

    print(f"\nMerged technical features with targets:")
    print(f"  Technical rows: {len(tech_df)}")
    print(f"  Merged rows: {len(merged)}")
    print(f"  Tickers: {merged['ticker'].nunique()}")
    print(f"  Quarters: {merged['quarter_end'].nunique()}")

    return merged


def compute_3m_forward_targets(
    daily_data: dict[str, pd.DataFrame],
    spy_daily: pd.DataFrame,
    quarter_dates: pd.DatetimeIndex,
    horizon_days: int = 63,
) -> pd.DataFrame:
    """
    Compute 3-month (63 trading day) forward excess returns vs SPY
    at clean calendar quarter-ends. Strictly no lookahead.
    """
    spy = spy_daily.sort_values('date').reset_index(drop=True)
    spy['spy_fwd_3m'] = spy['adj_close'].shift(-horizon_days) / spy['adj_close'] - 1.0
    spy_q = pd.merge_asof(
        pd.DataFrame({'quarter_end': pd.to_datetime(quarter_dates).sort_values()}),
        spy[['date', 'spy_fwd_3m']],
        left_on='quarter_end', right_on='date',
        direction='backward', tolerance=pd.Timedelta(days=10),
    ).dropna(subset=['spy_fwd_3m'])[['quarter_end', 'spy_fwd_3m']]

    rows = []
    q_df = pd.DataFrame({'quarter_end': pd.to_datetime(quarter_dates).sort_values()})
    for ticker, df in daily_data.items():
        if ticker == 'SPY':
            continue
        d = df.sort_values('date').reset_index(drop=True)
        d['fwd_return_3m'] = d['adj_close'].shift(-horizon_days) / d['adj_close'] - 1.0
        m = pd.merge_asof(
            q_df, d[['date', 'fwd_return_3m']],
            left_on='quarter_end', right_on='date',
            direction='backward', tolerance=pd.Timedelta(days=10),
        ).dropna(subset=['fwd_return_3m'])
        m['ticker'] = ticker
        rows.append(m[['ticker', 'quarter_end', 'fwd_return_3m']])

    targets = pd.concat(rows, ignore_index=True).merge(spy_q, on='quarter_end', how='inner')
    targets['excess_return_3m'] = targets['fwd_return_3m'] - targets['spy_fwd_3m']
    # Within-quarter cross-sectional rank in [0, 1]
    targets['excess_return_3m_rank'] = (
        targets.groupby('quarter_end')['excess_return_3m']
        .rank(pct=True, method='average')
    )
    return targets


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return technical feature columns using a strict allow-list."""
    allowed = (
        set(ALL_TECH_FEATURES)
        | {f'{c}_sector_zscore' for c in TECH_SECTOR_NORM_COLS}
        | {f'{c}_q_pctrank' for c in TECH_CROSS_SECTIONAL_COLS}
        | {f'{c}_sec_rel' for c in TECH_CROSS_SECTIONAL_COLS}
    )
    return [col for col in df.columns if col in allowed]


def preprocess_technical_data(
    tech_df: pd.DataFrame,
    fundamental_df: pd.DataFrame = None,
    targets_df: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline for technical data.

    Steps:
    1. Clip outliers
    2. Filter to calendar quarter-ends (when targets_df is supplied)
    3. Compute sector z-scores
    4. Compute cross-sectional ranks and sector-relative spreads
    5. Merge with target variables

    Pass targets_df (excess_return_3m / excess_return_3m_rank) for the clean
    3M calendar-quarter path. Otherwise fundamental_df supplies the legacy
    1Y fiscal-quarter targets.

    Parameters
    ----------
    tech_df : pd.DataFrame
        Raw technical features DataFrame
    fundamental_df : pd.DataFrame, optional
        Fundamental dataset with 1Y targets
    targets_df : pd.DataFrame, optional
        Clean calendar-quarter 3M targets

    Returns
    -------
    pd.DataFrame
        Preprocessed DataFrame ready for training
    """
    if fundamental_df is None and targets_df is None:
        raise ValueError("Provide fundamental_df or targets_df")

    print("\nPreprocessing technical data...")

    # Step 1: Clip outliers
    print("  - Clipping outliers...")
    df = clip_outliers(tech_df)

    # Step 2: Snap to calendar quarter-ends before cross-sectional features
    if targets_df is not None:
        print("  - Filtering to calendar quarter-ends...")
        df = filter_to_calendar_quarter_ends(df)

    # Step 3: Sector z-scores
    print("  - Computing sector z-scores...")
    df = compute_sector_zscores(df)

    # Step 4: Cross-sectional ranks & sector-relative spreads
    print("  - Computing cross-sectional ranks & sector spreads...")
    df = compute_cross_sectional_features(df)

    # Step 5: Merge with targets
    print("  - Merging with targets...")
    if targets_df is not None:
        df = merge_with_targets(
            df, targets_df, 'excess_return_3m', 'excess_return_3m_rank'
        )
    else:
        df = merge_with_targets(df, fundamental_df)

    print(f"\nPreprocessing complete. Shape: {df.shape}")

    return df
