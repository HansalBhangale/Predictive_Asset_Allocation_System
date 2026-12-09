"""
Evaluation module for performance prediction and risk scores.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats

TARGET_WINSOR_QUANTILES = (0.01, 0.99)


def winsorize_target_returns(
    df: pd.DataFrame,
    target_col: str,
    group_col: Optional[str] = None,
    limits: Tuple[float, float] = TARGET_WINSOR_QUANTILES,
) -> pd.Series:
    """Clip target returns within each cross-section to limit outlier domination.

    Raw 1-year returns can legitimately reach several hundred percent; a few
    such rows otherwise drive decile means and quartile stats.
    """
    if group_col and group_col in df.columns:
        return df.groupby(group_col)[target_col].transform(
            lambda s: s.clip(s.quantile(limits[0]), s.quantile(limits[1]))
        )
    return df[target_col].clip(df[target_col].quantile(limits[0]), df[target_col].quantile(limits[1]))


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = 'Model'
) -> Dict[str, float]:
    """
    Evaluate regression model predictions.

    Parameters
    ----------
    y_true : np.ndarray
        True values
    y_pred : np.ndarray
        Predicted values
    model_name : str
        Name for display

    Returns
    -------
    Dict[str, float]
        Evaluation metrics
    """
    # Remove NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {'error': 'No valid predictions'}

    # RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # MAE
    mae = np.mean(np.abs(y_true - y_pred))

    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    # Spearman rank correlation
    spearman_corr, spearman_p = stats.spearmanr(y_true, y_pred)

    # Information Coefficient (IC) - correlation between predictions and returns
    ic, ic_p = stats.pearsonr(y_pred, y_true)

    metrics = {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'spearman': spearman_corr,
        'spearman_p': spearman_p,
        'ic': ic,
        'ic_p': ic_p,
        'n_samples': len(y_true),
    }

    print(f"\n{model_name} Evaluation:")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  R²: {r2:.4f}")
    print(f"  Spearman Correlation: {spearman_corr:.4f} (p={spearman_p:.4f})")
    print(f"  IC (Pearson): {ic:.4f} (p={ic_p:.4f})")
    print(f"  Samples: {len(y_true)}")

    return metrics


def evaluate_cross_sectional(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    date_col: str = 'quarter_label',
    model_name: str = 'Model',
) -> Dict[str, float]:
    """Compute true cross-sectional Spearman IC, ICIR, and top-bottom decile spread."""
    clean = df.dropna(subset=[pred_col, target_col, date_col]).copy()
    clean['_target_w'] = winsorize_target_returns(clean, target_col, date_col)
    q_ics, q_top, q_bot = [], [], []

    for _, g in clean.groupby(date_col):
        if len(g) < 20:
            continue
        ic, _ = stats.spearmanr(g[pred_col], g['_target_w'])
        if np.isnan(ic):
            continue
        q_ics.append(ic)

        ranks = g[pred_col].rank(pct=True)
        q_top.append(g.loc[ranks >= 0.9, '_target_w'].mean())
        q_bot.append(g.loc[ranks <= 0.1, '_target_w'].mean())

    if not q_ics:
        return {'error': 'Insufficient quarterly cross-sections'}

    ics = np.array(q_ics)
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 1e-8 else 0.0
    pos_ic_pct = float(np.mean(ics > 0))
    top_ret = float(np.nanmean(q_top))
    bot_ret = float(np.nanmean(q_bot))

    print(f"\n{model_name} Cross-Sectional Evaluation ({len(ics)} quarters):")
    print(f"  Mean Rank IC: {mean_ic:.4f} ± {std_ic:.4f}")
    print(f"  ICIR:         {icir:.4f}")
    print(f"  % Positive:   {pos_ic_pct:.1%}")
    print(f"  Top-Bottom:   {top_ret - bot_ret:+.4f} (Top={top_ret:+.4f}, Bot={bot_ret:+.4f})")

    return {
        'model': model_name,
        'n_quarters': len(ics),
        'mean_ic': mean_ic,
        'std_ic': std_ic,
        'icir': icir,
        'pct_positive_ic': pos_ic_pct,
        'top_decile_return': top_ret,
        'bottom_decile_return': bot_ret,
        'long_short_spread': top_ret - bot_ret,
    }


def evaluate_top_bottom_decile(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    spy_col: Optional[str] = None
) -> Dict[str, float]:
    """
    Evaluate top/bottom decile hit rates.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with predictions and actual returns
    pred_col : str
        Prediction column name
    target_col : str
        Target column name
    spy_col : str, optional
        SPY return column for benchmark

    Returns
    -------
    Dict[str, float]
        Decile analysis results
    """
    df = df.copy()
    df = df.dropna(subset=[pred_col, target_col])
    group_col = 'quarter_label' if 'quarter_label' in df.columns else None
    df['_target_w'] = winsorize_target_returns(df, target_col, group_col)

    # Rank by prediction
    df['pred_rank'] = df[pred_col].rank(pct=True)

    # Top decile
    top_decile = df[df['pred_rank'] >= 0.9]
    top_return = top_decile['_target_w'].mean()
    top_hit_rate = (top_decile[target_col] > 0).mean()

    # Bottom decile
    bottom_decile = df[df['pred_rank'] <= 0.1]
    bottom_return = bottom_decile['_target_w'].mean()
    bottom_hit_rate = (bottom_decile[target_col] < 0).mean()

    # Long-short spread
    spread = top_return - bottom_return

    # Benchmark comparison
    if spy_col and spy_col in df.columns:
        spy_return = df[spy_col].mean()
        top_excess = top_return - spy_return
        bottom_excess = bottom_return - spy_return
    else:
        top_excess = top_return
        bottom_excess = bottom_return

    results = {
        'top_decile_return': top_return,
        'bottom_decile_return': bottom_return,
        'spread': spread,
        'top_hit_rate': top_hit_rate,
        'bottom_hit_rate': bottom_hit_rate,
        'top_excess': top_excess,
        'bottom_excess': bottom_excess,
        'n_top': len(top_decile),
        'n_bottom': len(bottom_decile),
    }

    print("\nTop/Bottom Decile Analysis:")
    print(f"  Top Decile Return: {top_return:.4f} (Hit Rate: {top_hit_rate:.2%})")
    print(f"  Bottom Decile Return: {bottom_return:.4f} (Hit Rate: {bottom_hit_rate:.2%})")
    print(f"  Long-Short Spread: {spread:.4f}")

    return results


def evaluate_risk_scores(
    risk_df: pd.DataFrame,
    df: pd.DataFrame,
    target_col: str = 'excess_return_1y',
    volatility_col: Optional[str] = None
) -> Dict[str, float]:
    """
    Validate risk scores against realized outcomes.

    Parameters
    ----------
    risk_df : pd.DataFrame
        Risk scores DataFrame
    df : pd.DataFrame
        Original data with realized returns
    target_col : str
        Target column name
    volatility_col : str, optional
        Column with realized volatility

    Returns
    -------
    Dict[str, float]
        Validation metrics
    """
    # Build the joint frame BEFORE dropping NaNs so risk_score, target, and
    # volatility stay aligned. Old code dropna'd first then tried to assign
    # df[volatility_col].values onto the shorter frame → length mismatch.
    base_cols = [target_col]
    if volatility_col and volatility_col in df.columns:
        base_cols.append(volatility_col)

    base = df[base_cols].copy()
    base[target_col] = winsorize_target_returns(
        df, target_col, 'quarter_label' if 'quarter_label' in df.columns else None
    )
    base = base.reset_index(drop=True)
    merged = pd.concat([risk_df.reset_index(drop=True), base], axis=1)
    merged = merged.dropna(subset=['risk_score', target_col])

    # Correlation with target return
    corr_return = merged['risk_score'].corr(merged[target_col])

    # Correlation with volatility (if available)
    if volatility_col and volatility_col in merged.columns:
        corr_vol = merged['risk_score'].corr(merged[volatility_col])
    else:
        corr_vol = None

    # Quartile analysis
    merged['risk_quartile'] = pd.qcut(merged['risk_score'], 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

    quartile_stats = merged.groupby('risk_quartile').agg({
        target_col: ['mean', 'std', 'count'],
        'risk_score': 'mean'
    })

    # Check monotonicity: higher risk -> higher volatility (std of returns)
    quartile_stds = [quartile_stats.loc[q, (target_col, 'std')] for q in ['Q1', 'Q2', 'Q3', 'Q4']]
    monotonic = all(quartile_stds[i] <= quartile_stds[i+1] for i in range(3))

    metrics = {
        'corr_with_return': corr_return,
        'corr_with_volatility': corr_vol,
        'quartile_monotonic': monotonic,
        'quartile_stats': quartile_stats.to_dict(),
        'n_samples': len(merged),
    }

    print("\nRisk Score Validation:")
    print(f"  Correlation with Return: {corr_return:.4f}")
    if corr_vol is not None:
        print(f"  Correlation with Volatility: {corr_vol:.4f}")
    print(f"  Quartile Monotonic (vol increases with risk): {monotonic}")
    print("\n  Return Stats by Risk Quartile:")
    print(quartile_stats.to_string())

    return metrics


def backtest_portfolio(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    n_quintiles: int = 5,
    by_quarter: bool = True
) -> pd.DataFrame:
    """
    Simple backtest: long top quintile by predicted alpha.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with predictions and returns
    pred_col : str
        Prediction column name
    target_col : str
        Target return column name
    n_quintiles : int
        Number of groups (default 5 for quintiles)
    by_quarter : bool
        Group by quarter for time-series analysis

    Returns
    -------
    pd.DataFrame
        Backtest results
    """
    df = df.copy()
    df = df.dropna(subset=[pred_col, target_col])
    df[target_col] = winsorize_target_returns(
        df, target_col, 'quarter_label' if 'quarter_label' in df.columns else None
    )

    if 'quarter' not in df.columns and 'year' not in df.columns:
        by_quarter = False

    if by_quarter and 'quarter_label' in df.columns:
        # Group by quarter
        results = []

        for quarter in df['quarter_label'].unique():
            q_df = df[df['quarter_label'] == quarter].copy()

            if len(q_df) < n_quintiles * 2:  # Need enough samples
                continue

            # Rank by prediction
            q_df['pred_rank'] = q_df[pred_col].rank(method='first', pct=True)
            q_df['quintile'] = pd.qcut(q_df['pred_rank'], n_quintiles, labels=False, duplicates='drop')

            # Compute returns by quintile
            for q in range(n_quintiles):
                quintile_df = q_df[q_df['quintile'] == q]
                results.append({
                    'quarter': quarter,
                    'quintile': q + 1,
                    'return': quintile_df[target_col].mean(),
                    'n_stocks': len(quintile_df),
                })

        results_df = pd.DataFrame(results)

        # Pivot to see quintile performance over time
        pivot = results_df.pivot(index='quarter', columns='quintile', values='return')

        print("\nPortfolio Backtest Results (by quarter):")
        print(f"  Top Quintile Mean Return: {results_df[results_df['quintile'] == n_quintiles]['return'].mean():.4f}")
        print(f"  Bottom Quintile Mean Return: {results_df[results_df['quintile'] == 1]['return'].mean():.4f}")
        print(f"  Long-Short Spread: {results_df[results_df['quintile'] == n_quintiles]['return'].mean() - results_df[results_df['quintile'] == 1]['return'].mean():.4f}")

        return results_df

    else:
        # Single-period analysis
        df['pred_rank'] = df[pred_col].rank(method='first', pct=True)
        df['quintile'] = pd.qcut(df['pred_rank'], n_quintiles, labels=False, duplicates='drop')

        results = df.groupby('quintile').agg({
            target_col: ['mean', 'std', 'count']
        }).reset_index()

        results.columns = ['quintile', 'mean_return', 'std_return', 'count']

        print("\nPortfolio Backtest Results:")
        for _, row in results.iterrows():
            print(f"  Quintile {int(row['quintile'])+1}: Return={row['mean_return']:.4f}, Std={row['std_return']:.4f}, N={int(row['count'])}")

        return results


def generate_evaluation_report(
    model_metrics: Dict,
    decile_results: Dict,
    risk_metrics: Optional[Dict] = None
) -> str:
    """
    Generate a text summary report of all evaluation results.

    Parameters
    ----------
    model_metrics : Dict
        Model evaluation metrics
    decile_results : Dict
        Top/bottom decile results
    risk_metrics : Dict, optional
        Risk score validation metrics

    Returns
    -------
    str
        Formatted report
    """
    report = []
    report.append("=" * 60)
    report.append("SP500 ML Model Evaluation Report")
    report.append("=" * 60)

    if 'n_quarters' in model_metrics:
        report.append("\n## Quarterly Cross-Sectional Performance")
        report.append(f"  Quarters: {model_metrics['n_quarters']}")
        report.append(f"  Mean Rank IC: {model_metrics['mean_ic']:.4f} ± {model_metrics['std_ic']:.4f}")
        report.append(f"  ICIR: {model_metrics['icir']:.4f}")
        report.append(f"  % Positive IC: {model_metrics['pct_positive_ic']:.1%}")
        report.append(f"  Top Decile Return: {model_metrics['top_decile_return']:.4f}")
        report.append(f"  Bottom Decile Return: {model_metrics['bottom_decile_return']:.4f}")
        report.append(f"  Long-Short Spread: {model_metrics['long_short_spread']:+.4f}")

    report.append("\n## Supplementary Regression Metrics")
    report.append(f"  RMSE: {model_metrics['rmse']:.4f}")
    report.append(f"  MAE: {model_metrics['mae']:.4f}")
    report.append(f"  R²: {model_metrics['r2']:.4f}")
    report.append(f"  Spearman Correlation: {model_metrics['spearman']:.4f}")
    report.append(f"  Pooled Pearson Correlation: {model_metrics['ic']:.4f}")

    report.append("\n## Pooled Decile Analysis (Supplementary)")
    report.append(f"  Top Decile Return: {decile_results['top_decile_return']:.4f}")
    report.append(f"  Bottom Decile Return: {decile_results['bottom_decile_return']:.4f}")
    report.append(f"  Long-Short Spread: {decile_results['spread']:.4f}")
    report.append(f"  Top Hit Rate: {decile_results['top_hit_rate']:.2%}")
    report.append(f"  Bottom Hit Rate: {decile_results['bottom_hit_rate']:.2%}")

    if risk_metrics:
        report.append("\n## Risk Score Validation")
        report.append(f"  Correlation with Return: {risk_metrics['corr_with_return']:.4f}")
        if risk_metrics.get('corr_with_volatility') is not None:
            report.append(f"  Correlation with Volatility: {risk_metrics['corr_with_volatility']:.4f}")
        report.append(f"  Quartile Monotonic: {risk_metrics['quartile_monotonic']}")

    report.append("\n" + "=" * 60)

    return "\n".join(report)