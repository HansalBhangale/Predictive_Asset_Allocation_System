"""
Risk Score computation module.
Computes a continuous risk score (0-100) from 6 risk components.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from .config import RISK_WEIGHTS


class RiskScorer:
    """
    Compute continuous risk scores (0-100) from multiple risk components.

    Risk components (all mapped to 0-100 via percentile rank):
    1. Leverage Risk (25%): debt_to_equity, net_debt/EBITDA, leverage_ratio
    2. Liquidity Risk (15%): inverted current_ratio, inverted cash_ratio
    3. Profitability Risk (15%): inverted ROE, inverted ROA, inverted margins
    4. Earnings Volatility (20%): revenue_growth_vol, net_income_vol, operating_margin_vol
    5. Valuation Risk (10%): sector-normalized PE, PB, EV/EBITDA
    6. Model Uncertainty (15%): prediction spread / std of predictions
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        self.weights = weights or RISK_WEIGHTS
        self.fitted_ = False

    # ------------------------------------------------------------------
    # HELPER: percentile-rank a raw composite score → 0-100
    # ------------------------------------------------------------------
    @staticmethod
    def _to_pct_rank(series: pd.Series, group_keys: Optional[pd.Series] = None) -> pd.Series:
        """Convert to 0-100 percentile rank strictly within each quarter."""
        if group_keys is not None:
            ranked = series.groupby(group_keys).rank(pct=True, na_option='keep') * 100
        else:
            ranked = series.rank(pct=True, na_option='keep') * 100
        return ranked.fillna(50.0)

    @staticmethod
    def _quarter_group_keys(df: pd.DataFrame) -> Optional[pd.Series]:
        if 'quarter_label' in df.columns:
            return df['quarter_label']
        if 'quarter_end' in df.columns:
            return pd.to_datetime(df['quarter_end']).dt.to_period('Q')
        return None

    # ------------------------------------------------------------------
    # COMPONENT 1: Leverage Risk
    # Higher debt = higher score = higher risk
    # ------------------------------------------------------------------
    def _compute_leverage_risk(self, df: pd.DataFrame) -> pd.Series:
        parts = []

        if 'debt_to_equity' in df.columns:
            parts.append(df['debt_to_equity'].fillna(df['debt_to_equity'].median()))

        if 'leverage_ratio' in df.columns:
            parts.append(df['leverage_ratio'].fillna(df['leverage_ratio'].median()))

        if 'net_debt' in df.columns and 'ebitda_ttm' in df.columns:
            nd_ebitda = (df['net_debt'] / df['ebitda_ttm'].replace(0, np.nan)).clip(-10, 10)
            parts.append(nd_ebitda.fillna(nd_ebitda.median()))

        if not parts:
            return pd.Series(50.0, index=df.index)

        # Average the raw components, then percentile-rank the composite
        composite = sum(parts) / len(parts)
        return self._to_pct_rank(composite, group_keys=self._quarter_group_keys(df))

    # ------------------------------------------------------------------
    # COMPONENT 2: Liquidity Risk
    # Lower liquidity = higher score = higher risk → invert before ranking
    # ------------------------------------------------------------------
    def _compute_liquidity_risk(self, df: pd.DataFrame) -> pd.Series:
        parts = []

        if 'current_ratio' in df.columns:
            # Invert: low current_ratio → high risk
            parts.append(-df['current_ratio'].fillna(df['current_ratio'].median()))

        if 'cash_ratio' in df.columns:
            parts.append(-df['cash_ratio'].fillna(df['cash_ratio'].median()))

        if not parts:
            return pd.Series(50.0, index=df.index)

        composite = sum(parts) / len(parts)
        return self._to_pct_rank(composite, group_keys=self._quarter_group_keys(df))

    # ------------------------------------------------------------------
    # COMPONENT 3: Profitability Risk
    # Lower profitability = higher risk → invert before ranking
    # ------------------------------------------------------------------
    def _compute_profitability_risk(self, df: pd.DataFrame) -> pd.Series:
        parts = []

        if 'roe' in df.columns:
            parts.append(-df['roe'].fillna(df['roe'].median()))

        if 'roa' in df.columns:
            parts.append(-df['roa'].fillna(df['roa'].median()))

        if 'operating_margin' in df.columns:
            parts.append(-df['operating_margin'].fillna(df['operating_margin'].median()))

        if 'net_margin' in df.columns:
            parts.append(-df['net_margin'].fillna(df['net_margin'].median()))

        if not parts:
            return pd.Series(50.0, index=df.index)

        composite = sum(parts) / len(parts)
        return self._to_pct_rank(composite, group_keys=self._quarter_group_keys(df))

    # ------------------------------------------------------------------
    # COMPONENT 4: Earnings Volatility
    # Higher volatility = higher risk (already works; keep rank approach)
    # ------------------------------------------------------------------
    def _compute_earnings_volatility(self, df: pd.DataFrame) -> pd.Series:
        parts = []

        if 'revenue_growth_vol' in df.columns:
            parts.append(df['revenue_growth_vol'].fillna(df['revenue_growth_vol'].median()))

        if 'net_income_vol' in df.columns:
            parts.append(df['net_income_vol'].fillna(df['net_income_vol'].median()))

        if 'operating_margin_vol' in df.columns:
            parts.append(df['operating_margin_vol'].fillna(df['operating_margin_vol'].median()))

        if 'return_volatility' in df.columns:
            parts.append(df['return_volatility'].fillna(df['return_volatility'].median()))

        if not parts:
            return pd.Series(50.0, index=df.index)

        composite = sum(parts) / len(parts)
        return self._to_pct_rank(composite, group_keys=self._quarter_group_keys(df))

    # ------------------------------------------------------------------
    # COMPONENT 5: Valuation Risk
    # Note: the risk scorer is allowed to consult price-derived ratios (PE,
    # PB, EV/EBITDA) because it runs AFTER the model has produced returns
    # and these reflect investor sentiment about how richly priced a name is.
    # If you want a fully price-independent risk score, set
    # `valuation_risk` weight to 0 in RISK_WEIGHTS.
    # ------------------------------------------------------------------
    def _compute_valuation_risk(self, df: pd.DataFrame) -> pd.Series:
        parts = []

        pe_col = 'pe_ratio_sector_zscore' if 'pe_ratio_sector_zscore' in df.columns else 'pe_ratio'
        if pe_col in df.columns:
            parts.append(df[pe_col].fillna(df[pe_col].median()))

        pb_col = 'pb_ratio_sector_zscore' if 'pb_ratio_sector_zscore' in df.columns else 'pb_ratio'
        if pb_col in df.columns:
            parts.append(df[pb_col].fillna(df[pb_col].median()))

        ev_col = 'ev_ebitda_sector_zscore' if 'ev_ebitda_sector_zscore' in df.columns else 'ev_ebitda'
        if ev_col in df.columns:
            parts.append(df[ev_col].fillna(df[ev_col].median()))

        if not parts:
            return pd.Series(50.0, index=df.index)

        composite = sum(parts) / len(parts)
        return self._to_pct_rank(composite, group_keys=self._quarter_group_keys(df))

    # ------------------------------------------------------------------
    # COMPONENT 6: Model Uncertainty  ← FIX for Bug 1
    # Old: |pred_1y - pred_3y/3| which = 0 when pred_3y = pred_1y * 3
    # New: uses prediction spread relative to cross-sectional std,
    #      so it's always non-zero and meaningful
    # ------------------------------------------------------------------
    def _compute_model_uncertainty(
        self,
        df: pd.DataFrame,
        pred_1y: np.ndarray,
        pred_3y: np.ndarray
    ) -> pd.Series:
        """Uncertainty proxy from divergence between 1y and 3y predictions.

        NaN handling: rows missing a 3y prediction (because no 3y target was
        observed at that quarter) fall back to the prediction-extremity proxy
        computed from observed 1y predictions only. No synthesised values.
        """
        pred_1y = np.asarray(pred_1y, dtype=float)
        pred_3y = np.asarray(pred_3y, dtype=float)

        annualised_3y = pred_3y / 3.0
        divergence = np.abs(pred_1y - annualised_3y)  # NaN-propagates row-wise

        pred_1y_zscore = np.abs(pred_1y - np.nanmedian(pred_1y))

        nan_div_frac = np.isnan(divergence).mean()
        # If divergence is mostly NaN or has near-zero variance, rely on
        # extremity alone — better than the previous "blend in RNG" hack.
        if nan_div_frac > 0.5 or np.nanstd(divergence) < 1e-8:
            composite = pd.Series(pred_1y_zscore, index=df.index)
        else:
            div_series = pd.Series(divergence, index=df.index)
            ext_series = pd.Series(pred_1y_zscore, index=df.index)
            # Per-row blend: where divergence is NaN, use extremity only.
            div_rank = div_series.rank(pct=True)
            ext_rank = ext_series.rank(pct=True)
            composite = pd.Series(
                np.where(div_rank.isna(), ext_rank, (div_rank + ext_rank) / 2) * 100,
                index=df.index,
            )

        return self._to_pct_rank(composite, group_keys=self._quarter_group_keys(df))

    # ------------------------------------------------------------------
    # PUBLIC API: fit / compute / validate  (unchanged signatures)
    # ------------------------------------------------------------------
    def fit(self, df, pred_1y, pred_3y):
        self.fitted_ = True
        return self

    def compute_risk_scores(
        self,
        df: pd.DataFrame,
        pred_1y: np.ndarray,
        pred_3y: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Compute the 0-100 risk score.

        If `pred_3y` is None (no 3y model trained), the model_uncertainty
        component is dropped and the remaining five components are
        renormalised so weights still sum to 1. This replaces the previous
        behaviour of synthesising pred_3y from RNG noise, which made the
        uncertainty signal meaningless.
        """
        if not self.fitted_:
            self.fit(df, pred_1y, pred_3y)

        leverage_risk      = self._compute_leverage_risk(df)
        liquidity_risk     = self._compute_liquidity_risk(df)
        profitability_risk = self._compute_profitability_risk(df)
        earnings_volatility= self._compute_earnings_volatility(df)
        valuation_risk     = self._compute_valuation_risk(df)

        weights = dict(self.weights)

        if pred_3y is None:
            # Drop model_uncertainty, renormalise remaining five components.
            mu_weight = weights.pop('model_uncertainty', 0.0)
            keep_sum = sum(weights.values())
            if keep_sum > 0:
                weights = {k: v / keep_sum for k, v in weights.items()}
            model_uncertainty = pd.Series(np.nan, index=df.index)
        else:
            model_uncertainty = self._compute_model_uncertainty(df, pred_1y, pred_3y)

        total_risk = (
            weights['leverage_risk']      * leverage_risk +
            weights['liquidity_risk']     * liquidity_risk +
            weights['profitability_risk'] * profitability_risk +
            weights['earnings_volatility']* earnings_volatility +
            weights['valuation_risk']     * valuation_risk
        )
        if pred_3y is not None:
            total_risk = total_risk + weights['model_uncertainty'] * model_uncertainty

        total_risk = total_risk.clip(0, 100)

        return pd.DataFrame({
            'risk_score':          total_risk,
            'leverage_risk':       leverage_risk,
            'liquidity_risk':      liquidity_risk,
            'profitability_risk':  profitability_risk,
            'earnings_volatility': earnings_volatility,
            'valuation_risk':      valuation_risk,
            'model_uncertainty':   model_uncertainty,
        })

    def validate_risk_scores(
        self,
        risk_df: pd.DataFrame,
        df: pd.DataFrame,
        target_col: str = 'excess_return_1y',
        volatility_col: str = 'return_volatility',
    ) -> Dict:
        eval_df = pd.DataFrame(index=df.index)
        raw_target = pd.to_numeric(df[target_col], errors='coerce')

        if 'quarter_label' in df.columns:
            eval_df['target'] = raw_target.groupby(df['quarter_label']).transform(
                lambda s: s.clip(s.quantile(0.01), s.quantile(0.99)) if s.notna().sum() >= 5 else s
            )
        else:
            q_lo, q_hi = raw_target.quantile(0.01), raw_target.quantile(0.99)
            eval_df['target'] = raw_target.clip(q_lo, q_hi)

        eval_df['risk_score'] = pd.to_numeric(
            risk_df.reindex(df.index)['risk_score'], errors='coerce'
        )
        has_vol = volatility_col in df.columns
        if has_vol:
            eval_df['realized_vol'] = pd.to_numeric(df[volatility_col], errors='coerce')

        eval_df = eval_df.dropna(subset=['risk_score', 'target'])
        if len(eval_df) < 4:
            return {
                'correlation_with_return': None,
                'correlation_with_volatility': None,
                'quartile_stats': {},
                'quartile_monotonic': False,
                'volatility_quartile_monotonic': False,
            }

        eval_df['risk_quartile'] = pd.qcut(
            eval_df['risk_score'].rank(method='first'),
            4,
            labels=['Q1', 'Q2', 'Q3', 'Q4'],
        )

        return_by_q = eval_df.groupby('risk_quartile', observed=False)['target'].agg(
            ['mean', 'std', 'count']
        )
        correlation = float(eval_df['risk_score'].corr(eval_df['target']))
        quartile_stds = [float(return_by_q.loc[q, 'std']) for q in ['Q1', 'Q2', 'Q3', 'Q4']]
        return_monotonic = bool(all(quartile_stds[i] <= quartile_stds[i + 1] for i in range(3)))

        vol_corr = None
        vol_monotonic = None
        vol_by_q = None
        if has_vol and eval_df['realized_vol'].notna().sum() >= 4:
            vol_corr = float(eval_df['risk_score'].corr(eval_df['realized_vol']))
            vol_by_q = eval_df.groupby('risk_quartile', observed=False)['realized_vol'].agg(
                ['mean', 'std', 'count']
            )
            vol_means = [float(vol_by_q.loc[q, 'mean']) for q in ['Q1', 'Q2', 'Q3', 'Q4']]
            vol_monotonic = bool(all(vol_means[i] <= vol_means[i + 1] for i in range(3)))

        metrics = {
            'correlation_with_return': correlation,
            'correlation_with_volatility': vol_corr,
            'quartile_stats': return_by_q.to_dict(),
            'quartile_monotonic': return_monotonic,
            'volatility_quartile_monotonic': vol_monotonic,
        }

        print("\nRisk Score Validation (empirical):")
        print(f"  Correlation with winsorized return: {correlation:+.4f}")
        if vol_corr is not None:
            print(f"  Correlation with realized volatility: {vol_corr:+.4f}")
        print(f"  Score range: {eval_df['risk_score'].min():.1f} – {eval_df['risk_score'].max():.1f}")
        print(f"  Return quartile std monotonic (Q1..Q4): {return_monotonic}")
        if vol_monotonic is not None:
            print(f"  Realized vol quartile mean monotonic (Q1..Q4): {vol_monotonic}")
        print("\n  Winsorized Return Stats by Risk Quartile:")
        print(return_by_q.to_string())
        if vol_by_q is not None:
            print("\n  Realized Volatility by Risk Quartile:")
            print(vol_by_q.to_string())

        return metrics


def compute_risk_score(df, pred_1y, pred_3y):
    scorer = RiskScorer()
    return scorer.compute_risk_scores(df, pred_1y, pred_3y)