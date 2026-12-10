"""
Build a verified Point-in-Time S&P 500 constituent history (`data/sp500_pit_membership.csv`).

Sources:
  1. Base (1996 -> mid-2026): fja05680/sp500 historical components CSV (complete roster snapshots)
  2. Roll-forward (mid-2026 -> present): Wikipedia `Historical_components_of_the_S&P_500` changes table
  3. Fallback (if GitHub unreachable): Wikipedia `List_of_S&P_500_companies` + `Historical_components_of_the_S&P_500`

Usage:
    python scripts/build_pit_sp500.py
"""

from __future__ import annotations

import io
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "sp500_pit_membership.csv"

GITHUB_BASE = "https://raw.githubusercontent.com/fja05680/sp500/master/"
GITHUB_FILENAME = "S&P 500 Historical Components & Changes (Updated).csv"
GITHUB_PIT_URL = GITHUB_BASE + urllib.parse.quote(GITHUB_FILENAME)

WIKI_CURRENT_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_HISTORY_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; MeridianQuantEval/1.0)"}


def _http_get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _clean_ticker(val) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip().upper()
    s = re.sub(r"\[.*?\]", "", s).strip()
    if not s or s in {"NAN", "NONE", "-", "—"}:
        return ""
    # Strip trailing -YYYYMM delisting tags (e.g. AAL-199702 -> AAL) without breaking BF-B / BRK-B
    s = re.sub(r"-\d{6}$", "", s)
    # Match Yahoo/local cache convention (BRK.B -> BRK-B)
    s = s.replace(".", "-")
    return s


def _flatten_cols(df: pd.DataFrame) -> List[str]:
    out = []
    for col in df.columns:
        if isinstance(col, tuple):
            out.append("_".join(str(x).strip().lower() for x in col))
        else:
            out.append(str(col).strip().lower())
    return out


def fetch_github_pit_base() -> pd.DataFrame:
    """Download complete 1996-2026 PIT roster snapshots from fja05680/sp500."""
    print(f"Fetching base PIT dataset: {GITHUB_PIT_URL}")
    text = _http_get_text(GITHUB_PIT_URL, timeout=45)
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df.columns or "tickers" not in df.columns:
        raise ValueError(f"Unexpected columns in GitHub PIT CSV: {list(df.columns)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["date", "tickers"]).sort_values("date").reset_index(drop=True)

    # Clean every ticker list and drop duplicate dates (keep latest)
    cleaned_rows: List[Tuple[pd.Timestamp, Set[str]]] = []
    for dt, raw in zip(df["date"], df["tickers"]):
        members = {t for t in (_clean_ticker(x) for x in str(raw).split(",")) if t}
        if members:
            cleaned_rows.append((dt, members))

    by_date: Dict[pd.Timestamp, Set[str]] = {}
    for dt, members in cleaned_rows:
        by_date[dt] = members

    out = pd.DataFrame(
        [{"date": dt, "members": members} for dt, members in sorted(by_date.items())]
    )
    print(
        f"  Loaded {len(out)} GitHub PIT snapshots: "
        f"{out['date'].min().date()} -> {out['date'].max().date()} "
        f"(latest count={len(out['members'].iloc[-1])})"
    )
    return out


def fetch_wikipedia_changes() -> pd.DataFrame:
    """
    Fetch historical S&P 500 additions/removals from Wikipedia's dedicated
    `Historical_components_of_the_S&P_500` page.
    Returns DataFrame with columns: [dt, added, removed].
    """
    print(f"Fetching recent constituent changes: {WIKI_HISTORY_URL}")
    html = _http_get_text(WIKI_HISTORY_URL, timeout=30)
    tables = pd.read_html(io.StringIO(html))

    parsed_frames: List[pd.DataFrame] = []
    for tbl in tables:
        cols = _flatten_cols(tbl)
        date_col = next((c for c in cols if "date" in c or "effective" in c), None)
        added_col = next(
            (c for c in cols if "added" in c and ("ticker" in c or "symbol" in c)), None
        )
        removed_col = next(
            (c for c in cols if "removed" in c and ("ticker" in c or "symbol" in c)), None
        )
        if date_col and added_col and removed_col:
            ch = tbl.copy()
            ch.columns = cols
            sub = pd.DataFrame({
                "dt": pd.to_datetime(ch[date_col], errors="coerce").dt.normalize(),
                "added": ch[added_col].map(_clean_ticker),
                "removed": ch[removed_col].map(_clean_ticker),
            }).dropna(subset=["dt"])
            if not sub.empty:
                parsed_frames.append(sub)

    if not parsed_frames:
        raise RuntimeError(
            "Could not find a changes table with Effective Date / Added Ticker / Removed Ticker "
            f"on {WIKI_HISTORY_URL}"
        )

    changes = (
        pd.concat(parsed_frames, ignore_index=True)
        .drop_duplicates()
        .sort_values("dt")
        .reset_index(drop=True)
    )
    print(
        f"  Loaded {len(changes)} Wikipedia change rows: "
        f"{changes['dt'].min().date()} -> {changes['dt'].max().date()}"
    )
    return changes


def roll_forward_with_changes(base_df: pd.DataFrame, changes_df: pd.DataFrame) -> pd.DataFrame:
    """Apply all Wikipedia additions/removals strictly after the last GitHub PIT date."""
    last_base_dt = base_df["date"].max()
    running: Set[str] = set(base_df.loc[base_df["date"] == last_base_dt, "members"].iloc[-1])

    newer = changes_df[changes_df["dt"] > last_base_dt].sort_values("dt")
    if newer.empty:
        print(f"  No Wikipedia changes newer than {last_base_dt.date()}.")
        return base_df

    extra_rows: List[Dict] = []
    for dt, grp in newer.groupby("dt", sort=True):
        for _, row in grp.iterrows():
            if row["removed"]:
                running.discard(row["removed"])
            if row["added"]:
                running.add(row["added"])
        extra_rows.append({"date": dt, "members": set(running)})

    print(
        f"  Applied {len(newer)} change rows across {len(extra_rows)} dates "
        f"({newer['dt'].min().date()} -> {newer['dt'].max().date()}; "
        f"final roster={len(running)})"
    )
    return pd.concat([base_df, pd.DataFrame(extra_rows)], ignore_index=True)


def fallback_wikipedia_only(changes_df: pd.DataFrame) -> pd.DataFrame:
    """Fallback reconstruction backward from current Wikipedia constituents if GitHub fails."""
    print(f"GitHub unavailable; falling back to Wikipedia current roster ({WIKI_CURRENT_URL})")
    html = _http_get_text(WIKI_CURRENT_URL, timeout=30)
    try:
        current_df = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    except ValueError:
        current_df = pd.read_html(io.StringIO(html))[0]

    sym_col = next(c for c in current_df.columns if "symbol" in str(c).lower())
    running: Set[str] = {t for t in (_clean_ticker(x) for x in current_df[sym_col]) if t}

    snapshots: List[Dict] = [{"date": pd.Timestamp.today().normalize(), "members": set(running)}]
    for dt, grp in changes_df.sort_values("dt", ascending=False).groupby("dt", sort=False):
        for _, row in grp.iterrows():
            if row["added"]:
                running.discard(row["added"])
            if row["removed"]:
                running.add(row["removed"])
        snapshots.append({"date": dt - pd.Timedelta(days=1), "members": set(running)})

    return pd.DataFrame(snapshots).sort_values("date").reset_index(drop=True)


def verify_and_save(pit_df: pd.DataFrame) -> None:
    pit_df = pit_df[pit_df["date"] >= pd.Timestamp("2005-01-01")].sort_values("date").reset_index(drop=True)

    def members_on(date_str: str) -> Set[str]:
        sub = pit_df[pit_df["date"] <= pd.Timestamp(date_str)]
        return sub["members"].iloc[-1] if not sub.empty else set()

    # Sanity checks against known S&P 500 inclusion dates (TSLA: Dec 2020, PLTR: Sep 2024)
    m_2012 = members_on("2012-01-04")
    m_2016 = members_on("2016-01-04")
    m_2020 = members_on("2020-01-02")
    m_2025 = members_on("2025-01-02")
    m_latest = pit_df["members"].iloc[-1]

    print("\n--- PIT SANITY CHECKS ---")
    for lbl, m in [
        ("2012-01-04", m_2012),
        ("2016-01-04", m_2016),
        ("2020-01-02", m_2020),
        ("2025-01-02", m_2025),
        (str(pit_df["date"].max().date()), m_latest),
    ]:
        print(
            f"  {lbl}: count={len(m):3d} | "
            f"AAPL={('AAPL' in m)!s:<5} TSLA={('TSLA' in m)!s:<5} PLTR={('PLTR' in m)!s:<5}"
        )

    assert "AAPL" in m_2012 and "AAPL" in m_2025, "Sanity check failed: AAPL missing."
    assert "TSLA" not in m_2020 and "TSLA" in m_2025, "Sanity check failed: TSLA inclusion date wrong."
    assert "PLTR" not in m_2020 and "PLTR" in m_2025, "Sanity check failed: PLTR inclusion date wrong."

    # Coverage report vs local daily price cache
    price_dir = ROOT / "cache" / "daily_prices"
    cached = {p.stem.upper() for p in price_dir.glob("*.csv")} if price_dir.exists() else set()
    print("\n--- LOCAL PRICE CACHE COVERAGE ---")
    for lbl, m in [("2012-01-04", m_2012), ("2016-01-04", m_2016), ("2020-01-02", m_2020), ("2025-01-02", m_2025)]:
        cov = sum(1 for t in m if t in cached)
        print(f"  {lbl}: {cov:3d} / {len(m):3d} PIT members present in cache/daily_prices ({cov / max(len(m), 1) * 100:.1f}%)")

    # Save in `date,tickers` format expected by evaluation/run_verdict.py
    out_rows = [
        {"date": str(dt.date()), "tickers": ",".join(sorted(m))}
        for dt, m in zip(pit_df["date"], pit_df["members"])
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out_rows).to_csv(OUT_PATH, index=False)
    print(f"\nSaved {len(out_rows)} verified PIT snapshots -> {OUT_PATH}")


def main() -> None:
    changes_df: Optional[pd.DataFrame] = None
    try:
        changes_df = fetch_wikipedia_changes()
    except Exception as exc:
        print(f"Warning: could not fetch Wikipedia changes ({exc})")

    try:
        base_df = fetch_github_pit_base()
        if changes_df is not None:
            pit_df = roll_forward_with_changes(base_df, changes_df)
        else:
            pit_df = base_df
    except Exception as exc:
        print(f"Warning: GitHub PIT fetch failed ({exc})")
        if changes_df is None:
            raise RuntimeError("Both GitHub PIT base and Wikipedia changes fetch failed.") from exc
        pit_df = fallback_wikipedia_only(changes_df)

    verify_and_save(pit_df)


if __name__ == "__main__":
    main()