"""
Per-Stock SHAP Explainability Module.

Computes exact TreeSHAP feature attributions for only the selected portfolio
holdings (~10 stocks), returning the top Fundamental and Technical ML drivers
per ticker in under a second.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd


def _clean_feature_name(name: str) -> str:
    """Make raw snake_case feature names readable in the UI."""
    return (
        name.replace("_sector_zscore", " (Sector Z)")
        .replace("_zscore", " (Z)")
        .replace("_pct", " %")
        .replace("_", " ")
        .strip()
        .title()
    )


def _unwrap_lgbm(obj):
    """Unwrap LightGBMModel (which stores LGBMRegressor in .model_) or return as-is."""
    if hasattr(obj, "model_") and obj.model_ is not None:
        return obj.model_
    return obj


def _compute_model_shap(
    tickers: List[str],
    predictor: object,
    feature_names: Optional[List[str]],
    df: pd.DataFrame,
    top_k: int = 3,
) -> Dict[str, List[Dict]]:
    """Compute top-K SHAP drivers per ticker for a Fundamental or Technical model."""
    if predictor is None or df is None or df.empty or not tickers:
        return {}

    try:
        import shap
    except ImportError:
        return {}

    # Latest available feature row per requested ticker
    sub = df[df["ticker"].isin(tickers)].copy()
    if sub.empty:
        return {}

    date_col = next((c for c in ("quarter_end", "date") if c in sub.columns), None)
    if date_col:
        sub = sub.sort_values(date_col)
    latest = sub.groupby("ticker", as_index=False).last()
    latest_tickers = [str(t) for t in latest["ticker"].values]

    # Build a list of (lgbm_estimator, fold_features, fold_medians) tuples
    fold_specs = []
    if hasattr(predictor, "folds_") and predictor.folds_:
        # Use the 3 most recent walk-forward folds (matching ensemble recency weighting)
        for fold in predictor.folds_[-3:]:
            f_feats = fold.get("features", [])
            if f_feats and all(f in latest.columns for f in f_feats):
                fold_specs.append((
                    _unwrap_lgbm(fold["model"]),
                    f_feats,
                    fold.get("medians"),
                ))
    elif feature_names:
        avail = [f for f in feature_names if f in latest.columns]
        if avail:
            medians = df[avail].replace([np.inf, -np.inf], np.nan).median()
            fold_specs.append((_unwrap_lgbm(predictor), avail, medians))

    if not fold_specs:
        return {}

    # Exponential recency weights matching WalkForwardEnsemble (decay=0.75)
    n_valid = len(fold_specs)
    raw_w = np.array([0.75 ** (n_valid - 1 - i) for i in range(n_valid)], dtype=float)
    weights = raw_w / raw_w.sum()

    # Accumulate recency-weighted SHAP values per ticker and feature name
    # (safe even if different folds have slightly different feature lists)
    accum_shap: Dict[str, Dict[str, float]] = {t: {} for t in latest_tickers}
    accum_val: Dict[str, Dict[str, float]] = {t: {} for t in latest_tickers}
    any_success = False

    for (est, f_feats, f_medians), w in zip(fold_specs, weights):
        X_f = latest[f_feats].copy().replace([np.inf, -np.inf], np.nan)
        if f_medians is not None:
            X_f = X_f.fillna(f_medians)
        X_f = X_f.fillna(0.0)

        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(X_f)
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv, dtype=float)
        if sv.ndim == 3:
            sv = sv[:, :, -1]

        any_success = True
        for row_idx, ticker in enumerate(latest_tickers):
            for col_idx, feat in enumerate(f_feats):
                accum_shap[ticker][feat] = accum_shap[ticker].get(feat, 0.0) + w * float(sv[row_idx, col_idx])
                accum_val[ticker][feat] = float(X_f.iloc[row_idx, col_idx])

    if not any_success:
        return {}

    results: Dict[str, List[Dict]] = {}
    for ticker in latest_tickers:
        feat_map = accum_shap[ticker]
        top_feats = sorted(feat_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        results[ticker] = [
            {
                "feature": _clean_feature_name(feat),
                "raw_feature": feat,
                "shap": sv_val,
                "value": accum_val[ticker].get(feat, 0.0),
                "direction": "positive" if sv_val >= 0 else "negative",
            }
            for feat, sv_val in top_feats
        ]

    return results


def explain_portfolio_stocks(
    tickers: List[str],
    fund_model: object,
    fund_features: Optional[List[str]],
    fund_df: pd.DataFrame,
    tech_model: object,
    tech_features: Optional[List[str]],
    tech_df: pd.DataFrame,
    top_k: int = 3,
) -> Dict[str, Dict[str, List[Dict]]]:
    """
    Compute top Fundamental and Technical SHAP drivers for each stock in `tickers`.

    Returns
    -------
    dict
        {ticker: {'fundamental': [...], 'technical': [...]}}
    """
    fund_exp = _compute_model_shap(tickers, fund_model, fund_features, fund_df, top_k=top_k)
    tech_exp = _compute_model_shap(tickers, tech_model, tech_features, tech_df, top_k=top_k)

    out: Dict[str, Dict[str, List[Dict]]] = {}
    for t in tickers:
        if t in fund_exp or t in tech_exp:
            out[t] = {
                "fundamental": fund_exp.get(t, []),
                "technical": tech_exp.get(t, []),
            }
    return out