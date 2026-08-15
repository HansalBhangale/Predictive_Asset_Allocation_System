"""
Feature set definition and selection.
"""

import pandas as pd
from typing import List, Set
from .config import (
    BALANCE_SHEET_COLS, INCOME_STATEMENT_COLS, CASH_FLOW_COLS,
    PROFITABILITY_COLS, LIQUIDITY_COLS, GROWTH_COLS, VALUATION_COLS,
    TTM_COLS, MARKET_COLS, TARGET_COLS, EXCLUDE_COLS, SECTOR_NORMALIZE_COLS,
    ALLOWED_BASE_FEATURES, PRICE_DERIVED_COLS,
)


# Suffix patterns that are allowed if the base column is allowed.
# e.g., if 'revenue' is allowed then 'revenue_lag_1', 'revenue_momentum',
# 'revenue_sector_zscore' are all allowed.
_ALLOWED_SUFFIXES = ('_lag_1', '_lag_2', '_lag_4', '_momentum', '_sector_zscore')


def get_exclude_columns() -> List[str]:
    """Get list of columns to exclude from features."""
    return EXCLUDE_COLS.copy()


def get_target_columns() -> List[str]:
    """Get list of target columns."""
    return TARGET_COLS.copy()


def _is_allowed_feature(col: str, allowed_base: Set[str], forbidden_base: Set[str]) -> bool:
    """Decide whether `col` is in the allow-list.

    A column qualifies if:
      - it appears directly in `allowed_base`, OR
      - it strips to an allowed base via one of `_ALLOWED_SUFFIXES`.

    A column is rejected (regardless of suffix) if it derives from anything in
    `forbidden_base` (price/market-cap/valuation-multiple family).
    """
    # Reject anything that strips to a forbidden base
    for fb in forbidden_base:
        if col == fb or col.startswith(fb + '_'):
            return False

    if col in allowed_base:
        return True

    for suf in _ALLOWED_SUFFIXES:
        if col.endswith(suf):
            base = col[: -len(suf)]
            if base in allowed_base:
                return True
    return False


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return the model's feature columns using a strict allow-list.

    A column is included only when it is in `ALLOWED_BASE_FEATURES` (or a
    permitted derivative — lag, momentum, sector z-score). Price-derived
    columns in `PRICE_DERIVED_COLS` are forbidden even if they accidentally
    pass another rule. This is the production-grade replacement for the old
    deny-list, which silently leaked `market_cap`, `enterprise_value`, and
    `return_volatility` (computed from stock_price) into training.
    """
    allowed_base = set(ALLOWED_BASE_FEATURES)
    forbidden_base = set(PRICE_DERIVED_COLS)

    feature_cols = [
        col for col in df.columns
        if _is_allowed_feature(col, allowed_base, forbidden_base)
    ]
    return feature_cols


def get_feature_stats(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    Get statistics for feature columns (missing %, dtype, unique count).
    """
    stats = []
    for col in feature_cols:
        if col in df.columns:
            stats.append({
                'column': col,
                'missing_pct': df[col].isna().mean() * 100,
                'dtype': str(df[col].dtype),
                'unique_count': df[col].nunique(),
                'min': df[col].min() if df[col].dtype in ['float64', 'int64'] else None,
                'max': df[col].max() if df[col].dtype in ['float64', 'int64'] else None,
            })

    return pd.DataFrame(stats)


def print_feature_summary(df: pd.DataFrame, feature_cols: List[str]) -> None:
    """Print summary of feature columns."""
    print(f"\nFeature Summary:")
    print(f"  Total features: {len(feature_cols)}")

    # Count by category
    categories = {
        'Balance Sheet': BALANCE_SHEET_COLS,
        'Income Statement': INCOME_STATEMENT_COLS,
        'Cash Flow': CASH_FLOW_COLS,
        'Profitability': PROFITABILITY_COLS,
        'Liquidity': LIQUIDITY_COLS,
        'Growth': GROWTH_COLS,
        'Valuation': VALUATION_COLS,
        'TTM': TTM_COLS,
    }

    for cat_name, cat_cols in categories.items():
        count = sum(1 for c in cat_cols if c in feature_cols)
        print(f"  {cat_name}: {count} features")

    # Count engineered features
    engineered = ['asset_turnover', 'interest_coverage', 'cash_to_debt',
                  'earnings_quality', 'log_market_cap', 'net_debt',
                  'leverage_ratio', 'capex_to_revenue', 'working_capital_ratio',
                  'fcf_yield']
    engineered_count = sum(1 for c in engineered if c in feature_cols)
    print(f"  Engineered: {engineered_count} features")

    # Count volatility features
    vol_features = [c for c in feature_cols if 'volatility' in c or c.endswith('_vol')]
    print(f"  Volatility: {len(vol_features)} features")

    # Count sector z-score features
    zscore_features = [c for c in feature_cols if c.endswith('_sector_zscore')]
    print(f"  Sector Z-scores: {len(zscore_features)} features")

    # Count lag features
    lag_features = [c for c in feature_cols if '_lag_' in c]
    print(f"  Temporal Lags: {len(lag_features)} features")

    # Count momentum features
    momentum_features = [c for c in feature_cols if '_momentum' in c]
    print(f"  Momentum: {len(momentum_features)} features")