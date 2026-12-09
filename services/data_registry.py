"""
Data Registry — Process-wide singleton for ML models and market data.

Replaces Streamlit's @st.cache_resource / @st.cache_data so FastAPI can
preload models and daily prices once at startup (--workers 1).
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from composite.loaders import load_daily_prices_panel, load_risk_model_artifact

logger = logging.getLogger(__name__)


def get_base_path() -> Path:
    """Project root directory."""
    return Path(__file__).parent.parent


class DataRegistry:
    """Holds preloaded models and DataFrames in memory."""

    def __init__(self, base_path: Optional[Path] = None) -> None:
        self.base_path = base_path or get_base_path()
        self._loaded = False

        self.risk_model: Optional[object] = None
        self.risk_features: list = []

        self.fund_model: Optional[object] = None
        self.fund_features: list = []
        self.fund_df: pd.DataFrame = pd.DataFrame()

        self.tech_model: Optional[object] = None
        self.tech_features: list = []
        self.tech_df: pd.DataFrame = pd.DataFrame()

        self.daily_prices: pd.DataFrame = pd.DataFrame()
        self.spy_daily: pd.DataFrame = pd.DataFrame()
        self.stock_risk_df: pd.DataFrame = pd.DataFrame()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_all(self) -> None:
        """Preload all models and datasets once into memory."""
        if self._loaded:
            return

        logger.info("DataRegistry: loading models and market data from %s", self.base_path)
        self._load_risk_model()
        self._load_fundamental()
        self._load_technical()
        self._load_prices()
        self._load_stock_risk_scores()
        self._loaded = True
        logger.info("DataRegistry: preload complete.")

    def _load_risk_model(self) -> None:
        path = self.base_path / "risk prediction" / "risk_tolerance_model.pkl"
        try:
            data = load_risk_model_artifact(path)
            self.risk_model = data.get("model")
            self.risk_features = data.get("features", [])
        except Exception as exc:
            logger.error("Failed to load risk model from %s: %s", path, exc)

    def _load_model_preferring_ensemble(
        self, ensemble_path: Path, single_path: Path
    ) -> Tuple[Optional[object], list]:
        if ensemble_path.exists():
            try:
                from sp500_ml.ensemble import WalkForwardEnsemble
                ens = WalkForwardEnsemble.load(str(ensemble_path))
                return ens, ens.feature_names_
            except Exception as exc:
                logger.warning("Ensemble load failed (%s); falling back to single model.", exc)

        try:
            with open(single_path, "rb") as f:
                model_data = pickle.load(f)
            return model_data.get("model"), model_data.get("feature_names", [])
        except Exception as exc:
            logger.error("Failed to load model from %s: %s", single_path, exc)
            return None, []

    def _load_fundamental(self) -> None:
        self.fund_model, self.fund_features = self._load_model_preferring_ensemble(
            self.base_path / "output" / "model_1y_ensemble.pkl",
            self.base_path / "output" / "model_1y.pkl",
        )
        data_path = self.base_path / "output" / "preprocessed_data.csv"
        try:
            self.fund_df = pd.read_csv(data_path)
        except Exception as exc:
            logger.error("Failed to load fundamental data from %s: %s", data_path, exc)

    def _load_technical(self) -> None:
        self.tech_model, self.tech_features = self._load_model_preferring_ensemble(
            self.base_path / "output_technical" / "model_1y_ensemble.pkl",
            self.base_path / "output_technical" / "model_1y.pkl",
        )
        tech_path = self.base_path / "output_technical" / "technical_features_preprocessed.csv"
        if not tech_path.exists():
            tech_path = self.base_path / "output_technical" / "technical_features.csv"
        try:
            self.tech_df = pd.read_csv(tech_path)
        except Exception as exc:
            logger.error("Failed to load technical data from %s: %s", tech_path, exc)

    def _load_prices(self) -> None:
        path = self.base_path / "daily_prices_all.csv"
        try:
            self.daily_prices, self.spy_daily = load_daily_prices_panel(path)
        except Exception as exc:
            logger.error("Failed to load daily prices from %s: %s", path, exc)

    def _load_stock_risk_scores(self) -> None:
        path = self.base_path / "output_composite" / "stock_risk_scores.csv"
        if path.exists():
            try:
                self.stock_risk_df = pd.read_csv(path)
            except Exception as exc:
                logger.error("Failed to load stock risk scores: %s", exc)


# Module-level singleton
registry = DataRegistry()


def predict_risk_score(features: Dict, model: object, feature_names: list) -> float:
    """Predict investor risk score (0-100) from SCF feature dict."""
    if not model or not feature_names:
        return 50.0
    try:
        feature_vector = [features.get(feat, 0) for feat in feature_names]
        X = np.array([feature_vector])
        return float(np.clip(model.predict(X)[0], 0, 100))
    except Exception as exc:
        logger.error("Risk prediction failed: %s", exc)
        return 50.0


def predict_stock_scores(
    df: pd.DataFrame, model: object, feature_names: list
) -> Dict[str, float]:
    """Predict stock scores for all tickers using an ensemble or single LGBM model."""
    if model is None or not feature_names or df.empty:
        return {}
    try:
        from sp500_ml.ensemble import WalkForwardEnsemble
        if isinstance(model, WalkForwardEnsemble):
            preds = model.predict(df)
        else:
            X = df[feature_names].copy()
            X = X.replace([np.inf, -np.inf], np.nan)
            X = X.fillna(X.median())
            preds = model.predict(X)
        return dict(zip(df["ticker"].values, preds.astype(float)))
    except Exception as exc:
        logger.error("Stock prediction failed: %s", exc)
        return {}