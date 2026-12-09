"""Live Macro Regime route."""

from fastapi import APIRouter
from services.portfolio_service import get_current_regime

router = APIRouter(prefix="/api/regime", tags=["regime"])


@router.get("/current")
def current_regime(use_regime: bool = True):
    return get_current_regime(use_regime=use_regime)