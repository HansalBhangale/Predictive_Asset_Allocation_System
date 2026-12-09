"""Portfolio generation and SHAP explainability routes."""

from fastapi import APIRouter, Depends, HTTPException, status

from api.schemas import ExplainRequest, InvestorProfileRequest
from api.security import get_current_user
from services.portfolio_service import explain_holdings, generate_portfolio_from_profile

router = APIRouter(prefix="/api/portfolio", tags=["portfolio"])


@router.post("/generate")
def generate_portfolio(
    req: InvestorProfileRequest,
    _user: dict = Depends(get_current_user),
):
    result = generate_portfolio_from_profile(
        profile_inputs=req.model_dump(),
        use_regime=req.use_regime,
        use_sentiment=req.use_sentiment,
        max_stocks=req.max_stocks,
    )
    if "error" in result:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result["error"],
        )
    return result


@router.post("/explain")
def explain_portfolio(
    req: ExplainRequest,
    _user: dict = Depends(get_current_user),
):
    explanations = explain_holdings(tickers=req.tickers, top_k=req.top_k)
    return {"explanations": explanations}