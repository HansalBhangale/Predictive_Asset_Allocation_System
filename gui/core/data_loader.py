"""
Data Loader Module - Model and Data Loading

Loads risk tolerance model, ML models, and price data with caching.
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# STUB CLASSES - Required for unpickling risk tolerance model
# =============================================================================


class PCABasedRiskScorer:
    """Stub for PCA-based risk scorer."""

    def __init__(self, df=None):
        self.df = df


class EmpiricalCorrelationScorer:
    """Stub for empirical correlation scorer."""

    def __init__(self, df=None):
        self.df = df


# =============================================================================
# PATH CONFIGURATION
# =============================================================================


def get_base_path() -> Path:
    """Get the base project path."""
    return Path(__file__).parent.parent.parent


def get_risk_model_path() -> Path:
    """Get path to risk tolerance model."""
    return get_base_path() / "risk prediction" / "risk_tolerance_model.pkl"


def get_fundamental_model_path() -> Path:
    """Path to single-train fundamental model (diagnostic fallback)."""
    return get_base_path() / "output" / "model_1y.pkl"


def get_technical_model_path() -> Path:
    """Path to single-train technical model (diagnostic fallback)."""
    return get_base_path() / "output_technical" / "model_1y.pkl"


def get_fundamental_ensemble_path() -> Path:
    """Path to walk-forward fundamental ensemble (preferred for inference)."""
    return get_base_path() / "output" / "model_1y_ensemble.pkl"


def get_technical_ensemble_path() -> Path:
    """Path to walk-forward technical ensemble (preferred for inference)."""
    return get_base_path() / "output_technical" / "model_1y_ensemble.pkl"


def get_fundamental_data_path() -> Path:
    """Get path to preprocessed fundamental data."""
    return get_base_path() / "output" / "preprocessed_data.csv"


def get_technical_data_path() -> Path:
    """Get path to technical features (preprocessed or raw)."""
    path = get_base_path() / "output_technical" / "technical_features_preprocessed.csv"
    if not path.exists():
        path = get_base_path() / "output_technical" / "technical_features.csv"
    return path


def get_daily_prices_path() -> Path:
    """Get path to daily prices data."""
    return get_base_path() / "daily_prices_all.csv"


# =============================================================================
# MODEL LOADING
# =============================================================================


@st.cache_resource
def load_risk_model() -> Tuple[Optional[object], Optional[list]]:
    """
    Load the risk tolerance prediction model.

    Returns
    -------
    Tuple[model, feature_names]
        - model: The trained risk tolerance model
        - feature_names: List of feature names expected by the model
    """
    import sys

    # pickle resolves classes from the module they were defined in at pickle
    # time.  The risk model was pickled with PCABasedRiskScorer and
    # EmpiricalCorrelationScorer living in __main__ (a training script).
    # In Streamlit's multi-page runner sys.modules['__main__'] points to the
    # Streamlit process itself, not app.py, so pickle cannot find the classes
    # there.  We inject the stubs directly into __main__ before unpickling so
    # pickle's attribute lookup succeeds regardless of which page is active.
    _main = sys.modules.get("__main__")
    if _main is not None:
        if not hasattr(_main, "PCABasedRiskScorer"):
            _main.PCABasedRiskScorer = PCABasedRiskScorer
        if not hasattr(_main, "EmpiricalCorrelationScorer"):
            _main.EmpiricalCorrelationScorer = EmpiricalCorrelationScorer

    path = get_risk_model_path()
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        return data.get("model"), data.get("features", [])
    except Exception as e:
        st.error(f"Failed to load risk model: {e}")
        return None, []


@st.cache_resource
def _load_model_preferring_ensemble(
    ensemble_path: Path,
    single_path: Path,
) -> Tuple[Optional[object], Optional[list]]:
    """Load the walk-forward ensemble if present; else the single-train model.

    Returns (predictor, feature_names). `predictor` exposes a `.predict(df)`
    method either way — `WalkForwardEnsemble` handles its own per-fold
    imputation; the single-train LGBM does not, so callers must impute
    themselves in the fallback path.
    """
    if ensemble_path.exists():
        try:
            from sp500_ml.ensemble import WalkForwardEnsemble
            ens = WalkForwardEnsemble.load(str(ensemble_path))
            return ens, ens.feature_names_
        except Exception as e:
            st.warning(f"Ensemble load failed ({e}); falling back to single-train model.")

    try:
        with open(single_path, "rb") as f:
            model_data = pickle.load(f)
        return model_data.get("model"), model_data.get("feature_names", [])
    except Exception as e:
        st.error(f"Failed to load model from {single_path}: {e}")
        return None, []


@st.cache_resource
def load_fundamental_model() -> Tuple[Optional[object], Optional[list], pd.DataFrame]:
    """Load fundamental predictor (ensemble preferred) and the panel data."""
    predictor, feature_names = _load_model_preferring_ensemble(
        get_fundamental_ensemble_path(),
        get_fundamental_model_path(),
    )
    try:
        df = pd.read_csv(get_fundamental_data_path())
    except Exception as e:
        st.error(f"Failed to load fundamental data: {e}")
        df = pd.DataFrame()
    return predictor, feature_names, df


@st.cache_resource
def load_technical_model() -> Tuple[Optional[object], Optional[list], pd.DataFrame]:
    """Load technical predictor (ensemble preferred) and the panel data."""
    predictor, feature_names = _load_model_preferring_ensemble(
        get_technical_ensemble_path(),
        get_technical_model_path(),
    )
    try:
        df = pd.read_csv(get_technical_data_path())
    except Exception as e:
        st.error(f"Failed to load technical data: {e}")
        df = pd.DataFrame()
    return predictor, feature_names, df


@st.cache_data
def load_daily_prices() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load daily prices and separate SPY.

    Returns
    -------
    Tuple[stock_prices, spy_prices]
        - stock_prices: DataFrame with columns [date, ticker, adj_close, ...]
        - spy_prices: DataFrame with SPY price data
    """
    path = get_daily_prices_path()

    try:
        df = pd.read_csv(path, parse_dates=["date"])
        spy = df[df["ticker"] == "SPY"].copy()
        stocks = df[df["ticker"] != "SPY"].copy()

        return stocks, spy
    except Exception as e:
        st.error(f"Failed to load daily prices: {e}")
        return pd.DataFrame(), pd.DataFrame()


@st.cache_data
def load_stock_risk_scores() -> pd.DataFrame:
    """Load stock risk scores from precomputed data."""
    path = get_base_path() / "output_composite" / "stock_risk_scores.csv"
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


# =============================================================================
# PREDICTION FUNCTIONS
# =============================================================================


def predict_risk_score(features: Dict, model: object, feature_names: list) -> float:
    """
    Predict investor risk score from features.

    Parameters
    ----------
    features : Dict
        Feature dictionary from build_model_features()
    model : object
        Trained risk tolerance model
    feature_names : list
        Expected feature names

    Returns
    -------
    float
        Risk score (0-100)
    """
    if not model or not feature_names:
        return 50.0

    try:
        # Create feature vector in correct order
        feature_vector = [features.get(feat, 0) for feat in feature_names]
        X = np.array([feature_vector])

        # Predict and clip to 0-100
        score = float(np.clip(model.predict(X)[0], 0, 100))
        return score
    except Exception as e:
        st.error(f"Risk prediction failed: {e}")
        return 50.0


def predict_stock_scores(
    df: pd.DataFrame, model: object, feature_names: list
) -> Dict[str, float]:
    """
    Predict stock scores for all tickers using a model.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ticker and feature columns
    model : object
        Trained ML model
    feature_names : list
        Feature column names

    Returns
    -------
    Dict[str, float]
        {ticker: score}
    """
    if model is None or not feature_names:
        return {}

    try:
        # WalkForwardEnsemble.predict accepts the raw df (it imputes per fold).
        # The single-train LGBM does not — we impute its features here.
        from sp500_ml.ensemble import WalkForwardEnsemble
        if isinstance(model, WalkForwardEnsemble):
            preds = model.predict(df)
        else:
            X = df[feature_names].copy()
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.fillna(X.median())
            preds = model.predict(X)

        # Map to ticker
        scores = dict(zip(df["ticker"].values, preds.astype(float)))
        return scores
    except Exception as e:
        st.error(f"Stock prediction failed: {e}")
        return {}


# =============================================================================
# INVESTOR PARAMETERS
# =============================================================================


def get_enhanced_investor_params(risk_score: float) -> Dict:
    """
    Get investor parameters from enhanced portfolio system.

    Uses the same params as portfolio_enhanced.py
    """
    from composite.portfolio_enhanced import get_enhanced_params

    return get_enhanced_params(risk_score)


def get_bucket_config(risk_score: float) -> Dict:
    """
    Get bucket configuration for investor.

    Uses the same logic as portfolio_enhanced.py
    """
    from composite.portfolio_enhanced import calculate_bucket_weights

    return calculate_bucket_weights(risk_score)
