"""Saved portfolios CRUD and rebalancing endpoints (MongoDB-backed)."""

from datetime import datetime, timezone
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status

from api.schemas import (
    RebalanceApplyRequest,
    RebalanceCalcRequest,
    SavePortfolioRequest,
)
from api.security import get_current_user
from composite.portfolio_enhanced import get_enhanced_params
from services.data_registry import registry
from services.database import (
    delete_portfolio,
    get_user_portfolios,
    record_rebalance_history,
    save_portfolio,
    update_portfolio,
)
from services.rebalance import (
    calculate_rebalance_actions,
    regenerate_target_from_buckets,
)

router = APIRouter(prefix="/api/portfolios", tags=["portfolios"])
COOLDOWN_DAYS = 90


def _serialize_doc(doc: dict) -> dict:
    """Convert datetime fields to ISO strings for JSON responses."""
    out = dict(doc)
    if isinstance(out.get("created_at"), datetime):
        out["created_at"] = out["created_at"].isoformat()
    if isinstance(out.get("rebalance_settings"), dict):
        rs = dict(out["rebalance_settings"])
        if isinstance(rs.get("last_rebalanced"), datetime):
            rs["last_rebalanced"] = rs["last_rebalanced"].isoformat()
        out["rebalance_settings"] = rs
    if isinstance(out.get("rebalance_history"), list):
        hist = []
        for entry in out["rebalance_history"]:
            e = dict(entry)
            if isinstance(e.get("date"), datetime):
                e["date"] = e["date"].isoformat()
            hist.append(e)
        out["rebalance_history"] = hist
    return out


def _get_owned_portfolio(portfolio_id: str, user_id: str) -> dict:
    portfolios = get_user_portfolios(user_id)
    match = next((p for p in portfolios if p.get("_id") == portfolio_id), None)
    if not match:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Portfolio not found")
    return match


@router.get("")
def list_portfolios(user: dict = Depends(get_current_user)):
    docs = get_user_portfolios(user["user_id"])
    return {"portfolios": [_serialize_doc(d) for d in docs]}


@router.post("", status_code=status.HTTP_201_CREATED)
def create_saved_portfolio(
    req: SavePortfolioRequest,
    user: dict = Depends(get_current_user),
):
    res = save_portfolio(
        user_id=user["user_id"],
        portfolio=req.portfolio,
        risk_score=req.risk_score,
        risk_category=req.risk_category,
        capital=req.capital,
        backtest=req.backtest,
        name=req.name,
    )
    if not res.get("success"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=res.get("error", "Failed to save portfolio"),
        )
    return res


@router.delete("/{portfolio_id}")
def remove_portfolio(portfolio_id: str, user: dict = Depends(get_current_user)):
    res = delete_portfolio(portfolio_id=portfolio_id, user_id=user["user_id"])
    if not res.get("success"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=res.get("error", "Portfolio not found"),
        )
    return {"success": True}


@router.post("/{portfolio_id}/rebalance/calculate")
def calculate_rebalance(
    portfolio_id: str,
    req: RebalanceCalcRequest,
    user: dict = Depends(get_current_user),
):
    p = _get_owned_portfolio(portfolio_id, user["user_id"])
    now = datetime.now(timezone.utc)

    created_at = p.get("created_at")
    if isinstance(created_at, datetime):
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        age_days = (now - created_at).days
    else:
        age_days = 0

    can_rebalance = age_days >= COOLDOWN_DAYS or req.risk_profile_changed
    if not can_rebalance:
        return {
            "locked": True,
            "portfolio_age_days": age_days,
            "days_remaining": max(0, COOLDOWN_DAYS - age_days),
            "actions": [],
            "summary": None,
        }

    if not registry.is_loaded:
        registry.load_all()

    risk_score = float(p.get("risk_score", 50.0))
    params = get_enhanced_params(risk_score)
    allocations = p.get("allocations", [])
    current_holdings = [a.get("ticker", "") for a in allocations if a.get("ticker")]

    comp_path = registry.base_path / "output_composite" / "composite_scores.csv"
    composite_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()

    target_allocations = regenerate_target_from_buckets(
        risk_score=risk_score,
        stock_risk_df=registry.stock_risk_df,
        bucket_weights=p.get("bucket_weights", []),
        buckets=p.get("buckets", []),
        top_n_per_bucket=params.get("min_holdings", 10),
        max_stocks=params.get("min_holdings", 10),
        current_holdings=current_holdings,
        portfolio_age_days=age_days,
        composite_df=composite_df,
    )

    latest_prices = {}
    if not registry.daily_prices.empty:
        dp = registry.daily_prices.dropna(subset=["ticker", "date", "adj_close"])
        latest = dp.sort_values("date").drop_duplicates("ticker", keep="last")
        latest_prices = dict(zip(latest["ticker"].str.upper(), latest["adj_close"]))

    result = calculate_rebalance_actions(
        current_allocations=allocations,
        target_allocations=target_allocations,
        threshold=req.threshold,
        current_capital=float(p.get("capital", 100_000.0)),
        latest_prices=latest_prices,
    )
    return {
        "locked": False,
        "portfolio_age_days": age_days,
        "days_remaining": 0,
        "target_allocations": target_allocations,
        **result,
    }


@router.post("/{portfolio_id}/rebalance/apply")
def apply_rebalance(
    portfolio_id: str,
    req: RebalanceApplyRequest,
    user: dict = Depends(get_current_user),
):
    _get_owned_portfolio(portfolio_id, user["user_id"])

    updated_settings = {
        "auto_rebalance": req.auto_rebalance,
        "rebalance_frequency": req.rebalance_frequency,
        "rebalance_threshold": req.rebalance_threshold,
        "last_rebalanced": datetime.now(timezone.utc),
    }

    res = update_portfolio(
        portfolio_id=portfolio_id,
        user_id=user["user_id"],
        allocations=req.allocations,
        rebalance_settings=updated_settings,
    )
    if not res.get("success"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=res.get("error", "Failed to apply rebalance"),
        )

    record_rebalance_history(
        portfolio_id=portfolio_id,
        user_id=user["user_id"],
        stocks_replaced=req.stocks_replaced,
        stocks_added=req.stocks_added,
        reason=req.reason,
    )
    return {"success": True}