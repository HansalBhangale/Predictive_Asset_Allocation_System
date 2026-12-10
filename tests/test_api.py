"""FastAPI integration tests: health, regime, auth guard, portfolio generation, async analytics."""

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.security import create_access_token


def test_health_and_regime():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["models_loaded"] is True

        r = client.get("/api/regime/current")
        assert r.status_code == 200
        assert r.json()["regime"] in {"Risk-On", "Neutral", "Risk-Off"}


def test_protected_routes_require_auth():
    with TestClient(app) as client:
        res = client.get("/api/auth/me")
        assert res.status_code == 401

        res = client.get("/api/portfolios")
        assert res.status_code == 401


def test_generate_portfolio_and_async_monte_carlo():
    token = create_access_token("test-user-1", "test@example.com", "Test User")
    headers = {"Authorization": f"Bearer {token}"}

    with TestClient(app) as client:
        payload = {
            "age": 32,
            "education": "Bachelor's",
            "occupation": "Employee/Salaried",
            "income": "$90K-$150K",
            "networth": "$200K-$700K",
            "assets": "$200K-$500K",
            "has_emergency": True,
            "has_savings": True,
            "has_mutual": True,
            "has_retirement": True,
            "capital": 100000,
            "use_regime": True,
            "use_sentiment": False,
        }
        gen = client.post("/api/portfolio/generate", json=payload, headers=headers)
        assert gen.status_code == 200
        body = gen.json()
        assert 0.0 <= body["risk_score"] <= 100.0
        assert len(body["portfolio"]["allocations"]) > 0

        mc_start = client.post(
            "/api/analytics/monte-carlo",
            json={
                "initial_capital": 100000,
                "annual_return": 0.12,
                "annual_vol": 0.16,
                "n_months": 24,
                "tier": "conservative",
                "n_simulations": 2000,
            },
            headers=headers,
        )
        assert mc_start.status_code == 202
        job_id = mc_start.json()["job_id"]

        poll = client.get(f"/api/analytics/jobs/{job_id}", headers=headers)
        assert poll.status_code == 200
        assert poll.json()["status"] == "completed"
        assert "var_95" in poll.json()["result"]


def test_backtest_equity_target_is_applied():
    token = create_access_token("test-user-2", "test2@example.com", "Test User")
    headers = {"Authorization": f"Bearer {token}"}
    portfolio = {
        "cash_weight": 10.0,
        "allocations": [
            {"ticker": "AAPL", "type": "Equity", "weight_pct": 45.0},
            {"ticker": "MSFT", "type": "Equity", "weight_pct": 45.0},
        ],
    }

    with TestClient(app) as client:
        start = client.post(
            "/api/analytics/backtest",
            json={
                "portfolio": portfolio,
                "start_date": "2024-01-02",
                "equity_target": 80.0,
            },
            headers=headers,
        )
        assert start.status_code == 202

        poll = client.get(
            f"/api/analytics/jobs/{start.json()['job_id']}", headers=headers
        )
        assert poll.status_code == 200
        body = poll.json()
        assert body["status"] == "completed", body.get("error")
        result = body["result"]
        assert result["mode"] == "static"
        assert result["equity_target"] == 80.0
        assert result["benchmark_weights"]["equity"] == pytest.approx(0.8, abs=0.01)