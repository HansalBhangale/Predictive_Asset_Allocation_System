"""Verify services/ has zero Streamlit imports and matches legacy backtest/risk outputs."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from gui.core.backtest import calculate_real_backtest as legacy_backtest
from services.backtest_service import (
    calculate_real_backtest as service_backtest,
    serialize_backtest_for_api,
)
from services.data_registry import predict_risk_score, registry
from services.mappings import build_model_features


def test_services_has_zero_streamlit_imports():
    services_dir = Path(__file__).parent.parent / "services"
    py_files = list(services_dir.rglob("*.py"))
    assert len(py_files) >= 6

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("streamlit"), f"Streamlit imported in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("streamlit"), f"Streamlit imported in {py_file}"


def test_backtest_service_parity_and_serialization():
    dates = pd.bdate_range("2024-01-02", periods=60)
    daily_prices = pd.concat([
        pd.DataFrame({"date": dates, "ticker": "AAA", "adj_close": 100.0 * (1.001 ** np.arange(60))}),
        pd.DataFrame({"date": dates, "ticker": "BBB", "adj_close": 50.0 * (1.0015 ** np.arange(60))}),
    ], ignore_index=True)
    spy_daily = pd.DataFrame({"date": dates, "ticker": "SPY", "adj_close": 400.0 * (1.0008 ** np.arange(60))})

    portfolio = {
        "cash_weight": 5.0,
        "allocations": [
            {"ticker": "AAA", "type": "Equity", "weight_pct": 50.0},
            {"ticker": "BBB", "type": "Equity", "weight_pct": 45.0},
        ],
    }

    res_legacy = legacy_backtest(portfolio, daily_prices, spy_daily, start_date="2024-01-02")
    res_service = service_backtest(portfolio, daily_prices, spy_daily, start_date="2024-01-02")

    for key in ("annual_return", "annual_volatility", "sharpe_ratio", "spy_annual_volatility", "spy_max_drawdown"):
        assert np.isclose(res_legacy[key], res_service[key], atol=1e-9), f"Mismatch on {key}"

    api_json = serialize_backtest_for_api(res_service)
    assert "cumulative_portfolio" not in api_json
    assert len(api_json["series"]["dates"]) == res_service["n_periods"]


def test_risk_prediction_service():
    registry.load_all()
    feats = build_model_features(
        age=35,
        education="Bachelor's",
        occupation="Employee/Salaried",
        income_range="$90K-$150K",
        networth_range="$200K-$700K",
        assets_range="$200K-$500K",
        has_emergency=True,
        has_savings=True,
        has_mutual=True,
        has_retirement=True,
    )
    score = predict_risk_score(feats, registry.risk_model, registry.risk_features)
    assert 0.0 <= score <= 100.0