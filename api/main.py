"""PAAS FastAPI Application Entrypoint (run with --workers 1 for shared in-memory registry)."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.config import settings
from api.routers import auth, regime
from services.data_registry import registry
from api.routers import analytics, auth, portfolio, regime, saved

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting PAAS API — preloading models & market data...")
    registry.load_all()
    yield
    logger.info("Shutting down PAAS API.")


app = FastAPI(
    title="PAAS Institutional API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(regime.router)
app.include_router(auth.router)
app.include_router(regime.router)
app.include_router(portfolio.router)
app.include_router(analytics.router)
app.include_router(saved.router)

@app.get("/api/health")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": registry.is_loaded,
        "tickers": int(registry.daily_prices["ticker"].nunique()) if not registry.daily_prices.empty else 0,
    }