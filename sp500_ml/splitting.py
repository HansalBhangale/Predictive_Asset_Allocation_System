"""
Train/validation/test splitting with exact label-end-date purging and
non-overlapping walk-forward validation + single final holdout.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional
from scipy import stats as scipy_stats
from .config import TIME_SPLIT


def _infer_horizon_months(target_col: Optional[str] = None, gap: Optional[int] = None) -> int:
    """Infer forward label horizon in months from target name or quarter gap."""
    if target_col:
        t = target_col.lower()
        if '3y' in t:
            return 36
        if '1y' in t:
            return 12
        if '6m' in t:
            return 6
        if '3m' in t:
            return 3
    if gap is not None and gap > 0:
        return int(gap) * 3
    return 12


def _compute_obs_and_label_end_dates(
    df: pd.DataFrame,
    horizon_months: int = 12,
) -> Tuple[pd.Series, pd.Series]:
    """
    Return (obs_date, label_end_date) for every row.

    When `available_date` (SEC filing date) is later than `quarter_end`,
    anchors the conservative label maturity to `max(quarter_end, available_date) + horizon`
    so late filings cannot leak across a purge boundary.
    """
    if 'quarter_end' in df.columns:
        obs_date = pd.to_datetime(df['quarter_end']).dt.tz_localize(None).dt.normalize()
    elif 'year' in df.columns:
        obs_date = pd.to_datetime(df['year'].astype(int).astype(str) + '-12-31')
    else:
        raise ValueError("DataFrame must have 'quarter_end' or 'year' column for time-based splitting")

    if 'label_end_date' in df.columns:
        label_end = pd.to_datetime(df['label_end_date']).dt.tz_localize(None).dt.normalize()
        return obs_date, label_end

    if 'available_date' in df.columns:
        avail = pd.to_datetime(df['available_date'], errors='coerce').dt.tz_localize(None).dt.normalize()
        anchor = obs_date.where(avail.isna() | (avail <= obs_date), avail)
    else:
        anchor = obs_date

    label_end = anchor + pd.DateOffset(months=horizon_months)
    return obs_date, label_end


def train_val_test_split(
    df: pd.DataFrame,
    train_end_year: int = None,
    val_start_year: int = None,
    val_end_year: int = None,
    test_start_year: int = None,
    target_col: str = None,
    horizon_months: int = None,
    purge: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data into train, validation, and final holdout test sets with
    exact label-end-date purging at each boundary.
    """
    train_end_year = train_end_year or TIME_SPLIT['train_end_year']
    val_start_year = val_start_year or TIME_SPLIT['val_start_year']
    val_end_year = val_end_year or TIME_SPLIT['val_end_year']
    test_start_year = test_start_year or TIME_SPLIT['test_start_year']

    if 'year' not in df.columns and 'quarter_end' not in df.columns:
        raise ValueError("DataFrame must have 'year' or 'quarter_end' column for time-based splitting")

    if target_col is None:
        if 'excess_return_3m' in df.columns and 'excess_return_1y' not in df.columns:
            target_col = 'excess_return_3m'
        else:
            target_col = 'excess_return_1y'

    h_months = horizon_months if horizon_months is not None else _infer_horizon_months(target_col)
    obs_date, label_end = _compute_obs_and_label_end_dates(df, horizon_months=h_months)

    val_start_dt = pd.Timestamp(f"{val_start_year}-01-01")
    test_start_dt = pd.Timestamp(f"{test_start_year}-01-01")

    if purge:
        train_mask = (obs_date < val_start_dt) & (label_end < val_start_dt)
        val_mask = (obs_date >= val_start_dt) & (obs_date < test_start_dt) & (label_end < test_start_dt)
        test_mask = obs_date >= test_start_dt
        n_purged_train = int(((obs_date < val_start_dt) & ~train_mask).sum())
        n_purged_val = int(((obs_date >= val_start_dt) & (obs_date < test_start_dt) & ~val_mask).sum())
    else:
        train_mask = df['year'] <= train_end_year
        val_mask = (df['year'] >= val_start_year) & (df['year'] <= val_end_year)
        test_mask = df['year'] >= test_start_year
        n_purged_train = 0
        n_purged_val = 0

    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    test_df = df[test_mask].copy()

    print(f"\nTime-based split (label-end purge={purge}, horizon={h_months}m):")
    print(
        f"  Train: label_end < {val_start_dt.date()} -> {len(train_df)} rows, "
        f"{train_df['ticker'].nunique()} companies (purged {n_purged_train} overlapping rows)"
    )
    print(
        f"  Val:   {val_start_dt.date()} <= obs < {test_start_dt.date()} & label_end < {test_start_dt.date()} -> "
        f"{len(val_df)} rows, {val_df['ticker'].nunique()} companies (purged {n_purged_val} overlapping rows)"
    )
    print(
        f"  Test:  obs >= {test_start_dt.date()} -> {len(test_df)} rows, "
        f"{test_df['ticker'].nunique()} companies"
    )

    return train_df, val_df, test_df


def filter_rows_with_target(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter out rows where target is NaN."""
    train_filtered = train_df.dropna(subset=[target_col])
    val_filtered = val_df.dropna(subset=[target_col])
    test_filtered = test_df.dropna(subset=[target_col])

    print(f"\nFiltered for target '{target_col}':")
    print(f"  Train: {len(train_filtered)}/{len(train_df)} rows with valid target")
    print(f"  Val: {len(val_filtered)}/{len(val_df)} rows with valid target")
    print(f"  Test: {len(test_filtered)}/{len(test_df)} rows with valid target")

    return train_filtered, val_filtered, test_filtered


def get_split_stats(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
) -> dict:
    """Get statistics for each split."""
    return {
        'train': {
            'n_rows': len(train_df),
            'n_companies': train_df['ticker'].nunique(),
            'year_range': (int(train_df['year'].min()), int(train_df['year'].max())) if len(train_df) else (None, None),
            'target_mean': float(train_df[target_col].mean()) if len(train_df) else None,
            'target_std': float(train_df[target_col].std()) if len(train_df) else None,
        },
        'val': {
            'n_rows': len(val_df),
            'n_companies': val_df['ticker'].nunique(),
            'year_range': (int(val_df['year'].min()), int(val_df['year'].max())) if len(val_df) else (None, None),
            'target_mean': float(val_df[target_col].mean()) if len(val_df) else None,
            'target_std': float(val_df[target_col].std()) if len(val_df) else None,
        },
        'test': {
            'n_rows': len(test_df),
            'n_companies': test_df['ticker'].nunique(),
            'year_range': (int(test_df['year'].min()), int(test_df['year'].max())) if len(test_df) else (None, None),
            'target_mean': float(test_df[target_col].mean()) if len(test_df) else None,
            'target_std': float(test_df[target_col].std()) if len(test_df) else None,
        },
    }


def evaluate_final_holdout(
    ensemble,
    df: pd.DataFrame,
    eval_target_col: str,
    holdout_start_year: int = None,
) -> Optional[Dict]:
    """
    Evaluate the trained walk-forward ensemble once on the untouched final holdout.
    """
    holdout_start_year = holdout_start_year or TIME_SPLIT['test_start_year']
    holdout_start_dt = pd.Timestamp(f"{holdout_start_year}-01-01")
    obs_date, _ = _compute_obs_and_label_end_dates(df, horizon_months=0)

    holdout_df = df[obs_date >= holdout_start_dt].dropna(subset=[eval_target_col]).copy()
    if holdout_df.empty or ensemble is None or getattr(ensemble, 'n_folds', 0) == 0:
        return None

    preds = ensemble.predict(holdout_df)
    y_true = holdout_df[eval_target_col].values

    ic, ic_p = scipy_stats.pearsonr(preds, y_true)
    spearman, spearman_p = scipy_stats.spearmanr(preds, y_true)

    # Cross-sectional mean rank IC across holdout quarters
    holdout_df = holdout_df.copy()
    holdout_df['_pred'] = preds
    obs_h, _ = _compute_obs_and_label_end_dates(holdout_df, horizon_months=0)
    holdout_df['_q'] = obs_h.dt.to_period('Q')

    q_ics = []
    for _, grp in holdout_df.groupby('_q'):
        if len(grp) >= 20:
            r, _ = scipy_stats.spearmanr(grp['_pred'].values, grp[eval_target_col].values)
            if not np.isnan(r):
                q_ics.append(float(r))

    q_min = str(holdout_df['_q'].min())
    q_max = str(holdout_df['_q'].max())

    return {
        'period': f"{q_min} to {q_max}",
        'holdout_start_year': int(holdout_start_year),
        'n_samples': int(len(holdout_df)),
        'n_quarters': int(holdout_df['_q'].nunique()),
        'ic': float(ic),
        'ic_p': float(ic_p),
        'spearman': float(spearman),
        'spearman_p': float(spearman_p),
        'mean_quarterly_rank_ic': float(np.mean(q_ics)) if q_ics else None,
        'std_quarterly_rank_ic': float(np.std(q_ics)) if q_ics else None,
        'pct_positive_quarters': float(np.mean(np.array(q_ics) > 0)) if q_ics else None,
    }


def walk_forward_cv(
    df: pd.DataFrame,
    feature_cols: List[str],
    train_target_col: str,
    eval_target_col: str,
    n_splits: int = 5,
    gap: int = 4,
    tune: bool = False,
    n_trials: int = 30,
    n_top_features: int = 40,
    build_ensemble: bool = False,
    holdout_start_year: int = None,
    horizon_months: int = None,
):
    """
    Non-overlapping purged walk-forward cross-validation + single untouched holdout.

    - Reserves `obs_date >= holdout_start_year` as a single untouched final holdout.
    - Purges development rows whose `label_end_date >= holdout_start_dt`.
    - Splits post-warmup development quarters into `n_splits` strictly disjoint
      validation folds; every fold's training set is purged by `label_end_date < val_start_dt`.
    - Reports each fold separately (no overlapping test windows).
    - When `build_ensemble=True`, attaches `.holdout_metrics` to the returned ensemble.
    """
    from .model_lgbm import LightGBMModel

    ensemble = None
    if build_ensemble:
        from .ensemble import WalkForwardEnsemble
        ensemble = WalkForwardEnsemble()

    holdout_start_year = holdout_start_year or TIME_SPLIT['test_start_year']
    holdout_start_dt = pd.Timestamp(f"{holdout_start_year}-01-01")
    h_months = horizon_months if horizon_months is not None else _infer_horizon_months(eval_target_col, gap)

    obs_date, label_end = _compute_obs_and_label_end_dates(df, horizon_months=h_months)
    obs_period = obs_date.dt.to_period('Q')

    # Keep only rows whose labels fully mature BEFORE the untouched final holdout
    dev_mask = (obs_date < holdout_start_dt) & (label_end < holdout_start_dt)
    n_purged_holdout = int(((obs_date < holdout_start_dt) & ~dev_mask).sum())

    target_cols_needed = list(dict.fromkeys([train_target_col, eval_target_col]))
    valid_target_mask = df[target_cols_needed].notna().all(axis=1)

    dev_df = df[dev_mask & valid_target_mask].copy()
    dev_obs = obs_date[dev_mask & valid_target_mask]
    dev_label_end = label_end[dev_mask & valid_target_mask]
    dev_period = obs_period[dev_mask & valid_target_mask]

    dev_quarters = sorted(dev_period.unique())
    min_train_quarters = 16  # 4-year minimum training history
    gap_quarters = max(0, int(gap)) if gap is not None else 0
    purge_quarters = max(1, gap_quarters, int(np.ceil(h_months / 3.0)))

    val_pool_start = min_train_quarters + purge_quarters
    if val_pool_start >= len(dev_quarters):
        raise ValueError(
            f"Not enough pre-holdout quarters ({len(dev_quarters)}) for "
            f"min_train={min_train_quarters} + purge={purge_quarters}."
        )

    val_pool = dev_quarters[val_pool_start:]
    actual_splits = min(n_splits, len(val_pool))
    val_chunks = [list(chunk) for chunk in np.array_split(val_pool, actual_splits) if len(chunk) > 0]

    fold_results = []

    print(
        f"\nPurged Walk-Forward CV: {len(val_chunks)} disjoint folds | "
        f"horizon={h_months}m | holdout >= {holdout_start_year}-01-01"
    )
    print(
        f"  Pre-holdout dev quarters: {dev_quarters[0]} to {dev_quarters[-1]} "
        f"({len(dev_quarters)} quarters; purged {n_purged_holdout} rows overlapping holdout)"
    )

    for fold_idx, val_periods in enumerate(val_chunks, start=1):
        val_start_dt = val_periods[0].start_time.normalize()
        val_end_dt = val_periods[-1].end_time.normalize()

        # Strictly disjoint validation block; training purged by exact label_end_date
        gap_cutoff_period = val_periods[0] - gap_quarters
        train_mask = (
            (dev_obs < val_start_dt)
            & (dev_label_end < val_start_dt)
            & (dev_period <= gap_cutoff_period)
        )
        val_mask = dev_period.isin(val_periods)
        n_purged_train = int(((dev_obs < val_start_dt) & ~train_mask).sum())

        fold_train = dev_df[train_mask].copy()
        fold_val = dev_df[val_mask].copy()

        if len(fold_train) < 100 or len(fold_val) < 30:
            print(
                f"\nFold {fold_idx}: Skipping ({val_periods[0]}-{val_periods[-1]}): "
                f"too few samples (train={len(fold_train)}, val={len(fold_val)})"
            )
            continue

        train_q_min = str(dev_period[train_mask].min())
        train_q_max = str(dev_period[train_mask].max())
        val_q_min = str(val_periods[0])
        val_q_max = str(val_periods[-1])
        train_period_str = f"{train_q_min}-{train_q_max}"
        val_period_str = f"{val_q_min}-{val_q_max}"

        print(f"\n{'='*50}")
        print(f"Fold {fold_idx} (disjoint validation window):")
        print(
            f"  Train: {train_period_str} (label_end < {val_start_dt.date()}, "
            f"n={len(fold_train)}, purged={n_purged_train})"
        )
        print(f"  Val:   {val_period_str} (n={len(fold_val)})")

        X_train = fold_train[feature_cols].replace([np.inf, -np.inf], np.nan)
        X_val = fold_val[feature_cols].replace([np.inf, -np.inf], np.nan)
        y_train = fold_train[train_target_col]
        y_val = fold_val[train_target_col]

        # Fit winsorization bounds and medians strictly on X_train
        lower_q = X_train.quantile(0.01)
        upper_q = X_train.quantile(0.99)
        X_train = X_train.clip(lower=lower_q, upper=upper_q, axis=1)
        X_val = X_val.clip(lower=lower_q, upper=upper_q, axis=1)

        medians = X_train.median()
        X_train = X_train.fillna(medians)
        X_val = X_val.fillna(medians)

        model = LightGBMModel(target_col=train_target_col)
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val, tune=False)

        pred_val = model.predict(X_val)
        val_target = fold_val[eval_target_col].values
        val_ic, val_ic_p = scipy_stats.pearsonr(pred_val, val_target)
        val_spearman, _ = scipy_stats.spearmanr(pred_val, val_target)

        importance_df = model.get_feature_importance()
        n_features = int(len(importance_df[importance_df['importance'] > 0]))

        fold_result = {
            'fold': fold_idx,
            'train_period': train_period_str,
            'val_period': val_period_str,
            'train_label_end_max': str(dev_label_end[train_mask].max().date()),
            'val_start_date': str(val_start_dt.date()),
            'val_end_date': str(val_end_dt.date()),
            'n_train': int(len(fold_train)),
            'n_purged_train': n_purged_train,
            'n_val': int(len(fold_val)),
            'n_features': n_features,
            'val_ic': float(val_ic),
            'val_ic_p': float(val_ic_p),
            'val_spearman': float(val_spearman),
        }
        fold_results.append(fold_result)

        print(f"  Val IC: {val_ic:+.4f} (p={val_ic_p:.4f}), Spearman: {val_spearman:+.4f}")

        if ensemble is not None:
            ensemble.add_fold(
                model=model,
                medians=medians,
                feature_cols=feature_cols,
                train_years=train_period_str,
                val_years=val_period_str,
            )

    if build_ensemble:
        ensemble.holdout_metrics = evaluate_final_holdout(
            ensemble, df, eval_target_col, holdout_start_year=holdout_start_year
        )
        return fold_results, ensemble
    return fold_results