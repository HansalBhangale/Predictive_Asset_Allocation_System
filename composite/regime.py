"""
Point-in-Time Macro Regime Detector.

Classifies market environment at each rebalance date using trailing SPY data only
(no lookahead):
  - Trend:      SPY price vs. 200-day SMA
  - Volatility: 63-day annualized realized volatility
  - Drawdown:   Trailing 126-day (6M) drawdown from peak
"""

import numpy as np
import pandas as pd


def detect_market_regime(spy_hist: pd.DataFrame) -> dict:
    """
    Detect market regime from point-in-time SPY daily history (date <= q_end).

    Returns
    -------
    dict with keys:
        regime          : 'Risk-On' | 'Neutral' | 'Risk-Off'
        fund_weight     : float (Fundamental model weight)
        tech_weight     : float (Technical 3M model weight)
        equity_exposure : float (1.0 = fully invested, 0.75 = 25% defensive T-bill/cash sleeve)
        sma200_ratio    : float
        vol_63d         : float
        dd_126d         : float
    """
    default = {
        'regime': 'Neutral',
        'fund_weight': 0.50,
        'tech_weight': 0.50,
        'equity_exposure': 1.00,
        'sma200_ratio': 1.0,
        'vol_63d': 0.15,
        'dd_126d': 0.0,
    }

    if spy_hist is None or len(spy_hist) < 200:
        return default

    spy = spy_hist.sort_values('date')
    prices = spy['adj_close'].dropna().values
    if len(prices) < 200:
        return default

    curr_price = float(prices[-1])
    sma_200 = float(np.mean(prices[-200:]))
    sma200_ratio = curr_price / sma_200 if sma_200 > 0 else 1.0

    # 63-day annualized realized volatility
    rets_63 = np.diff(prices[-64:]) / prices[-64:-1]
    vol_63d = float(np.std(rets_63, ddof=1) * np.sqrt(252.0))

    # Trailing 126-day (6M) drawdown from peak
    peak_126 = float(np.max(prices[-126:]))
    dd_126d = (curr_price / peak_126) - 1.0 if peak_126 > 0 else 0.0

    # Stress signals
    stress_count = int(sma200_ratio < 1.0) + int(vol_63d > 0.20) + int(dd_126d < -0.10)

    if stress_count >= 2 or (sma200_ratio < 1.0 and vol_63d > 0.18):
        return {
            'regime': 'Risk-Off',
            'fund_weight': 0.70,
            'tech_weight': 0.30,
            'equity_exposure': 0.75,
            'sma200_ratio': sma200_ratio,
            'vol_63d': vol_63d,
            'dd_126d': dd_126d,
        }
    elif sma200_ratio > 1.0 and vol_63d < 0.16 and dd_126d > -0.05:
        return {
            'regime': 'Risk-On',
            'fund_weight': 0.40,
            'tech_weight': 0.60,
            'equity_exposure': 1.00,
            'sma200_ratio': sma200_ratio,
            'vol_63d': vol_63d,
            'dd_126d': dd_126d,
        }

    return {
        'regime': 'Neutral',
        'fund_weight': 0.50,
        'tech_weight': 0.50,
        'equity_exposure': 1.00,
        'sma200_ratio': sma200_ratio,
        'vol_63d': vol_63d,
        'dd_126d': dd_126d,
    }