"""Head-to-head 3M (63d) Walk-Forward Benchmark: LightGBM vs PyTorch 1D-TCN."""
from sp500_ml.imputation import impute_and_scale
from sp500_ml.model_lgbm import LightGBMModel
from sp500_ml.evaluation import evaluate_cross_sectional
import numpy as np
import pandas as pd
from pathlib import Path
from sp500_technical.features import compute_all_features_vectorized
from sp500_technical.preprocessing import (
    compute_3m_forward_targets, get_feature_columns, preprocess_technical_data,
)
from sp500_ml.splitting import walk_forward_cv

# 1. Load daily prices & sector map
all_daily = pd.read_csv('daily_prices_all.csv', parse_dates=['date'])
daily_data = {t: g.sort_values('date').reset_index(drop=True) for t, g in all_daily.groupby('ticker')}
spy_daily = daily_data['SPY']

fund_df = pd.read_csv('sp500_fundamental_dataset.csv', usecols=['ticker', 'sector']).drop_duplicates()
sector_map = dict(zip(fund_df['ticker'], fund_df['sector']))

# Clean calendar quarter-ends (2007-03-31 to 2025-12-31)
quarter_dates = pd.date_range('2007-03-31', '2025-12-31', freq='QE')

# 2. Compute 3M targets + features on clean calendar quarters
targets_3m = compute_3m_forward_targets(daily_data, spy_daily, quarter_dates, horizon_days=63)
tech_df = compute_all_features_vectorized(daily_data, spy_daily, quarter_dates, sector_map)
df_3m = preprocess_technical_data(tech_df, targets_df=targets_3m)

# 3. Benchmark A: LightGBM 3M Walk-Forward (gap=1 quarter for 3M horizon)
feature_cols = get_feature_columns(df_3m)
lgbm_folds = walk_forward_cv(
    df_3m, feature_cols, 'excess_return_3m_rank', 'excess_return_3m',
    n_splits=5, gap=1, tune=False, n_top_features=30, build_ensemble=False,
)
lgbm_val = np.mean([r['val_ic'] for r in lgbm_folds])
lgbm_test = np.mean([r['test_ic'] for r in lgbm_folds if r['test_ic'] is not None])
print(f"\n[LightGBM 3M]  Val IC: {lgbm_val:.4f} | Test IC: {lgbm_test:.4f}")

# 4. Non-Overlapping OOS Verification & Feature Leakage Check (LightGBM 3M)
oos_frames = []
last_importance = None

for idx, r in enumerate(lgbm_folds):
    if r['test_years'] == 'N/A':
        continue

    tr_s, tr_e = map(int, r['train_years'].split('-'))
    va_s, va_e = map(int, r['val_years'].split('-'))
    te_s, te_e = map(int, r['test_years'].split('-'))

    # Cap test window so folds never overlap
    if idx + 1 < len(lgbm_folds) and lgbm_folds[idx + 1]['test_years'] != 'N/A':
        next_te_s = int(lgbm_folds[idx + 1]['test_years'].split('-')[0])
        te_e = min(te_e, next_te_s - 1)

    tr_df = df_3m[(df_3m['year'] >= tr_s) & (df_3m['year'] <= tr_e)]
    va_df = df_3m[(df_3m['year'] >= va_s) & (df_3m['year'] <= va_e)]
    te_df = df_3m[(df_3m['year'] >= te_s) & (df_3m['year'] <= te_e)]

    tr_t, va_t, te_t, _ = impute_and_scale(tr_df, va_df, te_df, feature_cols)
    model = LightGBMModel(target_col='excess_return_3m')
    model.fit(
        tr_t[feature_cols], tr_t['excess_return_3m_rank'],
        X_val=va_t[feature_cols], y_val=va_t['excess_return_3m_rank'],
        tune=False,
    )

    fold_oos = te_df[['ticker', 'quarter_end', 'year', 'excess_return_3m']].copy()
    fold_oos['pred'] = model.predict(te_t[feature_cols])
    oos_frames.append(fold_oos)
    last_importance = model.get_feature_importance(importance_type='gain')

oos_all = pd.concat(oos_frames, ignore_index=True)
print("\n=== STRICTLY NON-OVERLAPPING OOS (2016-2025) ===")
evaluate_cross_sectional(
    oos_all, 'pred', 'excess_return_3m',
    date_col='quarter_end', model_name='LightGBM 3M Non-Overlap OOS',
)
print("\n=== TOP 10 FEATURES (GAIN, LAST FOLD) ===")
print(last_importance.head(10).to_string(index=False))