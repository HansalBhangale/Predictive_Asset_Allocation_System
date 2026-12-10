"""Pydantic request and response schemas for PAAS API."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, EmailStr, Field


# --- Auth ---
class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class UserOut(BaseModel):
    user_id: str
    email: str
    name: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# --- Portfolio Generation ---
class InvestorProfileRequest(BaseModel):
    age: int = Field(..., ge=18, le=85)
    education: str
    occupation: str
    income: str
    networth: str
    assets: str
    has_emergency: bool = True
    has_savings: bool = True
    has_mutual: bool = True
    has_retirement: bool = True
    capital: float = Field(..., ge=1000, le=100_000_000)
    use_regime: bool = True
    use_sentiment: bool = True
    max_stocks: int = Field(default=10, ge=3, le=25)


class ExplainRequest(BaseModel):
    tickers: List[str] = Field(..., min_length=1, max_length=25)
    top_k: int = Field(default=5, ge=1, le=10)


# --- Analytics (Async Jobs) ---
class BacktestJobRequest(BaseModel):
    portfolio: Dict[str, Any]
    start_date: str = "2024-01-01"
    commission_bps: float = 5.0
    slippage_bps: float = 5.0
    use_dynamic_regime: bool = False
    equity_target: Optional[float] = Field(default=None, ge=5, le=95)


class PointInTimeBacktestRequest(BaseModel):
    risk_score: float = Field(..., ge=0, le=100)
    capital: float = Field(..., ge=1000)
    start_date: str = "2024-01-01"
    end_date: Optional[str] = None
    use_regime: bool = True
    equity_target: Optional[float] = Field(default=None, ge=5, le=95)
    commission_bps: float = 5.0
    slippage_bps: float = 5.0


class MonteCarloJobRequest(BaseModel):
    initial_capital: float = Field(..., ge=1000)
    annual_return: float
    annual_vol: float = Field(..., gt=0)
    spy_return: float = 0.10
    spy_vol: float = 0.15
    benchmark_return: Optional[float] = None
    benchmark_vol: Optional[float] = None
    benchmark_label: str = "Matched Benchmark"
    n_months: int = Field(default=24, ge=1, le=120)
    tier: Literal["conservative", "base", "optimistic"] = "base"
    n_simulations: int = Field(default=5000, ge=1000, le=25000)

# --- Saved Portfolios & Rebalancing ---
class SavePortfolioRequest(BaseModel):
    name: Optional[str] = None
    portfolio: Dict[str, Any]
    risk_score: float
    risk_category: str
    capital: float
    backtest: Dict[str, Any] = Field(default_factory=dict)


class RebalanceCalcRequest(BaseModel):
    threshold: float = Field(default=0.05, ge=0.01, le=0.25)
    risk_profile_changed: bool = False


class RebalanceApplyRequest(BaseModel):
    allocations: List[Dict[str, Any]]
    stocks_replaced: List[Dict[str, Any]] = Field(default_factory=list)
    stocks_added: List[Dict[str, Any]] = Field(default_factory=list)
    reason: Literal["scheduled", "risk_profile_change"] = "scheduled"
    auto_rebalance: bool = False
    rebalance_frequency: Literal["manual", "monthly", "quarterly"] = "quarterly"
    rebalance_threshold: float = Field(default=0.05, ge=0.01, le=0.25)