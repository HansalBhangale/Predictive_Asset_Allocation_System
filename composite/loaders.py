"""Shared loaders for risk model artifacts and daily price panels."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd


class PCABasedRiskScorer:
    """Stub for unpickling legacy risk_tolerance_model.pkl artifacts."""

    def __init__(self, df=None):
        self.df = df


class EmpiricalCorrelationScorer:
    """Stub for unpickling legacy risk_tolerance_model.pkl artifacts."""

    def __init__(self, df=None):
        self.df = df


_STUB_CLASSES = {
    "PCABasedRiskScorer": PCABasedRiskScorer,
    "EmpiricalCorrelationScorer": EmpiricalCorrelationScorer,
}


class _RiskModelUnpickler(pickle.Unpickler):
    """Resolve legacy __main__ stub classes without duplicating them per script."""

    def find_class(self, module: str, name: str):
        if name in _STUB_CLASSES:
            return _STUB_CLASSES[name]
        return super().find_class(module, name)


def load_risk_model_artifact(model_path: str | Path) -> Dict:
    """Load risk_tolerance_model.pkl safely from any entry point."""
    with open(Path(model_path), "rb") as f:
        return _RiskModelUnpickler(f).load()


def load_daily_prices_panel(
    csv_path: str | Path = "daily_prices_all.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load daily_prices_all.csv and split into (stock_prices, spy_daily)."""
    path = Path(csv_path)
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()

    df = pd.read_csv(path, parse_dates=["date"])
    spy_daily = df[df["ticker"] == "SPY"].copy()
    daily_prices = df[df["ticker"] != "SPY"].copy()
    return daily_prices, spy_daily