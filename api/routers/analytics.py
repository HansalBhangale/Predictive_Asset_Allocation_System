"""Async analytics jobs for historical backtesting and Monte Carlo projections."""

from datetime import datetime, timezone
import logging
from typing import Any, Dict
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from api.schemas import BacktestJobRequest, MonteCarloJobRequest
from api.security import get_current_user
from services.backtest_service import calculate_real_backtest, serialize_backtest_for_api
from services.data_registry import registry
from services.monte_carlo import calculate_var, run_monte_carlo

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/analytics", tags=["analytics"])

# In-memory job store (safe for single-worker deployment; pruned to last 200 jobs)
_JOBS: Dict[str, Dict[str, Any]] = {}
_MAX_JOBS = 200


def _create_job(user_id: str, job_type: str) -> str:
    if len(_JOBS) >= _MAX_JOBS:
        oldest_key = next(iter(_JOBS))
        _JOBS.pop(oldest_key, None)

    job_id = str(uuid.uuid4())
    _JOBS[job_id] = {
        "job_id": job_id,
        "user_id": user_id,
        "type": job_type,
        "status": "pending",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None,
        "error": None,
    }
    return job_id


def _run_backtest_job(job_id: str, req: BacktestJobRequest) -> None:
    _JOBS[job_id]["status"] = "running"
    try:
        if not registry.is_loaded:
            registry.load_all()
        bt = calculate_real_backtest(
            portfolio=req.portfolio,
            daily_prices=registry.daily_prices,
            spy_daily=registry.spy_daily,
            start_date=req.start_date,
            commission_bps=req.commission_bps,
            slippage_bps=req.slippage_bps,
        )
        _JOBS[job_id]["result"] = serialize_backtest_for_api(bt)
        _JOBS[job_id]["status"] = "completed"
    except Exception as exc:
        logger.exception("Backtest job %s failed", job_id)
        _JOBS[job_id]["status"] = "failed"
        _JOBS[job_id]["error"] = str(exc)


def _strip_all_values(mc_result: Dict[str, Any]) -> Dict[str, Any]:
    """Remove bulky 10,000-element raw path arrays before sending JSON to the client."""
    cleaned = dict(mc_result)
    for section in ("actual", "blend", "spy_baseline"):
        if section in cleaned and "percentiles" in cleaned[section]:
            cleaned[section] = dict(cleaned[section])
            cleaned[section]["percentiles"] = {
                str(k): {pk: pv for pk, pv in v.items() if pk != "all_values"}
                for k, v in cleaned[section]["percentiles"].items()
            }
    return cleaned


def _run_monte_carlo_job(job_id: str, req: MonteCarloJobRequest) -> None:
    _JOBS[job_id]["status"] = "running"
    try:
        mc = run_monte_carlo(
            initial_capital=req.initial_capital,
            annual_return=req.annual_return,
            annual_vol=req.annual_vol,
            spy_return=req.spy_return,
            spy_vol=req.spy_vol,
            n_simulations=req.n_simulations,
            time_horizons=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            n_months=req.n_months,
            tier=req.tier,
        )
        var_95 = calculate_var(mc, horizon=10, confidence_level=0.95)
        var_99 = calculate_var(mc, horizon=10, confidence_level=0.99)
        payload = _strip_all_values(mc)
        payload["var_95"] = var_95
        payload["var_99"] = var_99
        _JOBS[job_id]["result"] = payload
        _JOBS[job_id]["status"] = "completed"
    except Exception as exc:
        logger.exception("Monte Carlo job %s failed", job_id)
        _JOBS[job_id]["status"] = "failed"
        _JOBS[job_id]["error"] = str(exc)


@router.post("/backtest", status_code=status.HTTP_202_ACCEPTED)
def start_backtest_job(
    req: BacktestJobRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
):
    job_id = _create_job(user["user_id"], "backtest")
    background_tasks.add_task(_run_backtest_job, job_id, req)
    return {"job_id": job_id, "status": "pending"}


@router.post("/monte-carlo", status_code=status.HTTP_202_ACCEPTED)
def start_monte_carlo_job(
    req: MonteCarloJobRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user),
):
    job_id = _create_job(user["user_id"], "monte_carlo")
    background_tasks.add_task(_run_monte_carlo_job, job_id, req)
    return {"job_id": job_id, "status": "pending"}


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str, user: dict = Depends(get_current_user)):
    job = _JOBS.get(job_id)
    if not job or job["user_id"] != user["user_id"]:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return {
        "job_id": job["job_id"],
        "type": job["type"],
        "status": job["status"],
        "result": job["result"],
        "error": job["error"],
    }