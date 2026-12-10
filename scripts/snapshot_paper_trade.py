"""
Generate a tamper-evident quarterly forward paper-trading snapshot for all profiles.

Usage:
    python scripts/snapshot_paper_trade.py
    git add evaluation/paper_trades/
    git commit -m "chore(paper-trade): snapshot Q1 2027 target holdings"
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.data_registry import registry
from services.pit_backtest_service import build_investor_portfolio_as_of

CRITERIA_PATH = ROOT / "evaluation" / "verdict_criteria.json"
OUT_DIR = ROOT / "evaluation" / "paper_trades"


def main() -> None:
    criteria = json.loads(CRITERIA_PATH.read_text(encoding="utf-8"))
    if not registry.is_loaded:
        registry.load_all()

    as_of = str(registry.spy_daily["date"].max())[:10]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    snapshots = []
    for prof in criteria["profiles"]:
        p = build_investor_portfolio_as_of(
            risk_score=float(prof["risk_score"]),
            as_of_date=as_of,
            capital=100_000.0,
            use_regime=True,
            equity_target=None,
            reg=registry,
        )
        allocs = [
            {
                "ticker": a["ticker"],
                "type": a.get("type", "Equity"),
                "weight_pct": round(float(a["weight_pct"]), 4),
            }
            for a in p.get("allocations", [])
        ]
        snapshots.append({
            "profile": prof["name"],
            "risk_score": prof["risk_score"],
            "allocation_etf": prof["allocation_etf"],
            "cash_weight_pct": round(float(p.get("cash_weight", 0.0)), 4),
            "allocations": allocs,
        })

    payload = {
        "snapshot_utc": ts,
        "as_of_market_date": as_of,
        "profiles": snapshots,
    }
    canonical = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["holdings_sha256"] = hashlib.sha256(canonical).hexdigest()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"paper_snapshot_{as_of}_{ts}.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_file} (sha256={payload['holdings_sha256'][:16]})")


if __name__ == "__main__":
    main()