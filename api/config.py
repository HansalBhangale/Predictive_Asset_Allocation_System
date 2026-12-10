"""Backend configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load both: load_dotenv() does not override already-set vars, so root wins on duplicates.
for env_candidate in [Path(__file__).parent.parent / ".env", Path(__file__).parent.parent / "gui" / ".env"]:
    if env_candidate.exists():
        load_dotenv(dotenv_path=env_candidate)


class Settings:
    JWT_SECRET: str = os.getenv("JWT_SECRET", "dev-change-me-in-production-32bytes!")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))
    REFRESH_TOKEN_EXPIRE_DAYS: int = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))
    COOKIE_SECURE: bool = os.getenv("COOKIE_SECURE", "false").lower() == "true"
    CORS_ORIGINS: list[str] = [
        o.strip()
        for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if o.strip()
    ]


settings = Settings()