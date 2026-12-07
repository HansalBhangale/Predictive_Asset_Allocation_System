"""
XBRL Data Extractor
====================
Extracts structured quarterly financial data from SEC EDGAR company facts JSON.
Handles the complex mapping of XBRL tags with priority-ordered fallbacks,
fiscal period alignment, deduplication of restatements, and unit normalization.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from . import config
from .edgar_fetcher import fetch_company_facts
from .rate_limiter import SECClient

logger = logging.getLogger(__name__)


def _extract_fact_series(
    facts: dict,
    tags: list,
    start_year: int = config.START_YEAR,
    form_filter: str = "10-Q",
) -> pd.DataFrame:
    """
    Extract a time series for a financial concept from company facts.
    
    Tries multiple XBRL tags in priority order and returns the first
    one that has data. Handles both 'us-gaap' and 'dei' taxonomies.
    
    Args:
        facts: The 'facts' dict from company facts JSON
        tags: Priority-ordered list of XBRL tag names to try
        start_year: Only include data from this year onward
        form_filter: Filing form type to filter ("10-Q", "10-K", or None for all)
        
    Returns:
        DataFrame with columns: value, end, start, fy, fp, form, filed, tag_used
        Empty DataFrame if no data found for any tag.
    """
    taxonomies = {
        "us-gaap": facts.get("us-gaap", {}),
        "dei": facts.get("dei", {}),
        "ifrs-full": facts.get("ifrs-full", {}),
    }
    
    for tag in tags:
        # Determine which taxonomy this tag belongs to
        if tag in config.DEI_TAGS:
            taxonomy_name = "dei"
        else:
            taxonomy_name = "us-gaap"
        
        taxonomy_data = taxonomies.get(taxonomy_name, {})
        tag_data = taxonomy_data.get(tag)
        
        if tag_data is None:
            continue
        
        units = tag_data.get("units", {})
        
        # Try USD first, then USD/shares, then pure number
        records = []
        for unit_key in ["USD", "USD/shares", "shares", "pure"]:
            if unit_key in units:
                records = units[unit_key]
                break
        
        if not records:
            continue
        
        # Parse records into structured data
        rows = []
        for rec in records:
            fy = rec.get("fy")
            fp = rec.get("fp", "")
            form = rec.get("form", "")
            end = rec.get("end", "")
            start = rec.get("start", "")
            filed = rec.get("filed", "")
            val = rec.get("val")
            
            # Filter by year
            if fy is not None and int(fy) < start_year:
                continue
            
            # Filter by form type
            if form_filter and form != form_filter:
                continue
            
            # Filter to quarterly periods only (not annual aggregates in 10-Q)
            # Quarterly facts have fp in (Q1, Q2, Q3, Q4)
            if fp not in ("Q1", "Q2", "Q3", "Q4"):
                continue
            
            # CRITICAL: Filter by duration to distinguish single-quarter vs
            # cumulative (YTD) values. Flow metrics (revenue, income, cash flow)
            # have both in XBRL. We want ~90 day (single quarter) durations.
            # Balance sheet items (point-in-time) have no start date.
            if start and end:
                try:
                    start_dt = pd.Timestamp(start)
                    end_dt = pd.Timestamp(end)
                    duration_days = (end_dt - start_dt).days
                    # Keep only single-quarter durations (60-120 days)
                    # Reject cumulative/YTD values (>120 days)
                    if duration_days > 120:
                        continue
                except (ValueError, TypeError):
                    pass
            
            rows.append({
                "value": val,
                "end": end,
                "start": start,
                "fy": fy,
                "fp": fp,
                "form": form,
                "filed": filed,
                "tag_used": tag,
            })
        
        if rows:
            df = pd.DataFrame(rows)
            df["end"] = pd.to_datetime(df["end"], errors="coerce")
            df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            return df
    
    return pd.DataFrame()


BALANCE_SHEET_METRICS = {
    "total_assets", "total_liabilities", "stockholders_equity",
    "cash_and_equivalents", "current_assets", "current_liabilities",
    "long_term_debt", "short_term_debt", "total_debt",
    "book_value_per_share", "shares_outstanding", "shares_outstanding_dei",
}

def _deduplicate_facts(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the FIRST (as-reported, point-in-time) filing for each period end."""
    if df.empty:
        return df
    df = df.sort_values(["end", "filed"], ascending=[True, True])
    df = df.drop_duplicates(subset=["end"], keep="first")
    return df.sort_values("end").reset_index(drop=True)

def _extract_fy_series(facts: dict, tags: list, start_year: int = config.START_YEAR) -> pd.DataFrame:
    """Extract annual (10-K, fp=='FY') facts for Q4 derivation."""
    taxonomies = {
        "us-gaap": facts.get("us-gaap", {}),
        "dei": facts.get("dei", {}),
        "ifrs-full": facts.get("ifrs-full", {}),
    }
    for tag in tags:
        tax = taxonomies.get("dei" if tag in config.DEI_TAGS else "us-gaap", {})
        tag_data = tax.get(tag)
        if not tag_data:
            continue
        units = tag_data.get("units", {})
        records = next((units[k] for k in ["USD", "USD/shares", "shares", "pure"] if k in units), [])
        rows = []
        for rec in records:
            fy = rec.get("fy")
            if fy is not None and int(fy) < start_year:
                continue
            if rec.get("form") != "10-K" or rec.get("fp") != "FY":
                continue
            start, end = rec.get("start", ""), rec.get("end", "")
            # For flow items, require ~full year (300-400 days); balance sheet has no start
            if start and end:
                days = (pd.Timestamp(end) - pd.Timestamp(start)).days
                if not (300 <= days <= 400):
                    continue
            rows.append({
                "value": rec.get("val"),
                "end": end,
                "fy": fy,
                "fp": "Q4",
                "form": "10-K",
                "filed": rec.get("filed", ""),
                "tag_used": tag,
            })
        if rows:
            df = pd.DataFrame(rows)
            df["end"] = pd.to_datetime(df["end"], errors="coerce")
            df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            return _deduplicate_facts(df)
    return pd.DataFrame()

YTD_CASHFLOW_FIELDS = {
    "operating_cash_flow",
    "capital_expenditures",
    "investing_cash_flow",
    "financing_cash_flow",
    "depreciation_amortization",
}

def _collect_facts_for_tags(facts: dict, tags: list) -> list[dict]:
    """Return raw fact records for the first tag with data (priority fallback)."""
    taxonomies = {
        "us-gaap": facts.get("us-gaap", {}),
        "dei": facts.get("dei", {}),
        "ifrs-full": facts.get("ifrs-full", {}),
    }
    for tag in tags:
        tax = taxonomies.get("dei" if tag in config.DEI_TAGS else "us-gaap", {})
        units = (tax.get(tag) or {}).get("units", {})
        records = next((units[k] for k in ["USD", "USD/shares", "shares", "pure"] if k in units), [])
        rows = [
            {**rec, "tag_used": tag}
            for rec in records
            if rec.get("form") in ("10-Q", "10-K")
            and (rec.get("fy") is None or int(rec["fy"]) >= config.START_YEAR)
        ]
        if rows:
            return rows
    return []

def extract_ytd_cashflows(facts: list[dict], field_name: str) -> pd.DataFrame:
    """
    Extract Q1 (60-120d), YTD Q2 (150-210d), YTD Q3 (240-300d), and FY (330-400d)
    facts, then difference within each fiscal year to recover standalone Q1-Q4.
    """
    rows = []
    for f in facts:
        start = pd.to_datetime(f.get("start"), errors="coerce")
        end = pd.to_datetime(f.get("end"), errors="coerce")
        filed = pd.to_datetime(f.get("filed"), errors="coerce")
        val = f.get("val")
        if pd.isna(start) or pd.isna(end) or val is None:
            continue

        days = (end - start).days
        if 60 <= days <= 120:
            period_type = "Q1_OR_SINGLE"
        elif 150 <= days <= 210:
            period_type = "YTD_Q2"
        elif 240 <= days <= 300:
            period_type = "YTD_Q3"
        elif 330 <= days <= 400:
            period_type = "FY"
        else:
            continue

        rows.append({
            "fy": f.get("fy") or end.year,
            "fp": f.get("fp"),
            "start": start,
            "end": end,
            "filed": filed,
            "period_type": period_type,
            "val": float(val),
        })

    if not rows:
        return pd.DataFrame(columns=["quarter_end", "filed", field_name])

    df = (
        pd.DataFrame(rows)
        .sort_values(["end", "filed"])
        .drop_duplicates(subset=["fy", "period_type", "end"], keep="first")
    )

    out = []
    for fy, grp in df.groupby("fy"):
        # Prefer standalone Q1-Q4 if company actually reported 90-day cash flows
        q1 = grp[(grp["period_type"] == "Q1_OR_SINGLE") & (grp["fp"] == "Q1")]
        ytd_q2 = grp[grp["period_type"] == "YTD_Q2"]
        ytd_q3 = grp[grp["period_type"] == "YTD_Q3"]
        fy_row = grp[grp["period_type"] == "FY"]

        q1_val = q1["val"].iloc[-1] if not q1.empty else np.nan
        q2_ytd = ytd_q2["val"].iloc[-1] if not ytd_q2.empty else np.nan
        q3_ytd = ytd_q3["val"].iloc[-1] if not ytd_q3.empty else np.nan
        fy_val = fy_row["val"].iloc[-1] if not fy_row.empty else np.nan

        if not q1.empty:
            out.append({"quarter_end": q1["end"].iloc[-1], "filed": q1["filed"].iloc[-1], field_name: q1_val})
        if not ytd_q2.empty and pd.notna(q1_val):
            out.append({"quarter_end": ytd_q2["end"].iloc[-1], "filed": ytd_q2["filed"].iloc[-1], field_name: q2_ytd - q1_val})
        if not ytd_q3.empty and pd.notna(q2_ytd):
            out.append({"quarter_end": ytd_q3["end"].iloc[-1], "filed": ytd_q3["filed"].iloc[-1], field_name: q3_ytd - q2_ytd})
        if not fy_row.empty and pd.notna(q3_ytd):
            out.append({"quarter_end": fy_row["end"].iloc[-1], "filed": fy_row["filed"].iloc[-1], field_name: fy_val - q3_ytd})

    return pd.DataFrame(out)

def _extract_quarterly_with_q4(facts: dict, metric_name: str, tags: list) -> pd.DataFrame:
    """Extract Q1-Q3 from 10-Q and derive Q4 from 10-K."""
    q_df = _extract_fact_series(facts, tags, form_filter="10-Q")
    q_df = _deduplicate_facts(q_df) if not q_df.empty else pd.DataFrame()
    fy_df = _extract_fy_series(facts, tags)

    if fy_df.empty:
        return q_df

    if metric_name in BALANCE_SHEET_METRICS:
        # Balance sheet at FY end IS Q4
        combined = pd.concat([q_df, fy_df], ignore_index=True)
        return _deduplicate_facts(combined)

    # Flow metric: Q4 = FY - (Q1 + Q2 + Q3) for the same fiscal year
    if q_df.empty:
        return pd.DataFrame()

    q_sums = (
        q_df[q_df["fp"].isin(["Q1", "Q2", "Q3"])]
        .groupby("fy")["value"]
        .agg(["sum", "count"])
    )
    q4_rows = []
    for _, row in fy_df.iterrows():
        fy = row["fy"]
        if fy in q_sums.index and q_sums.loc[fy, "count"] == 3:
            q4_row = row.copy()
            q4_row["value"] = row["value"] - q_sums.loc[fy, "sum"]
            q4_rows.append(q4_row)

    if q4_rows:
        q4_df = pd.DataFrame(q4_rows)
        combined = pd.concat([q_df, q4_df], ignore_index=True)
        return _deduplicate_facts(combined)

    return q_df


def extract_xbrl(
    cik: str,
    ticker: str,
    client: SECClient,
    force_refresh: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Extract all quarterly financial data for a single company.
    
    Fetches the company facts JSON from EDGAR, then extracts each
    financial metric using the priority-ordered XBRL tag fallback map.
    
    Args:
        cik: Zero-padded 10-digit CIK
        ticker: Stock ticker symbol
        client: SECClient instance
        force_refresh: Skip cache
        
    Returns:
        DataFrame with one row per quarter, columns for each financial metric.
        Returns None if no data could be extracted.
    """
    # Fetch raw company facts
    company_data = fetch_company_facts(cik, client, force_refresh)
    if company_data is None:
        return None
    
    facts = company_data.get("facts", {})
    entity_name = company_data.get("entityName", ticker)
    
    # Extract each financial metric
    metric_dfs = {}
    
    for metric_name, tags in config.XBRL_TAG_MAP.items():
        if metric_name in YTD_CASHFLOW_FIELDS:
            df = pd.DataFrame()
            for tag in tags:
                raw_facts = _collect_facts_for_tags(facts, [tag])
                candidate = extract_ytd_cashflows(raw_facts, metric_name) if raw_facts else pd.DataFrame()
                if not candidate.empty:
                    df = candidate.rename(columns={"quarter_end": "end", metric_name: "value"})
                    df["fy"] = pd.to_datetime(df["end"]).dt.year
                    df["fp"] = "Q" + pd.to_datetime(df["end"]).dt.quarter.astype(str)
                    df["tag_used"] = tag
                    break
            if df.empty:
                continue
        else:
            df = _extract_quarterly_with_q4(facts, metric_name, tags)
        if not df.empty:
            df = _deduplicate_facts(df)
            metric_dfs[metric_name] = df[["end", "value", "fy", "fp", "tag_used", "filed"]].rename(
                columns={
                    "value": metric_name,
                    "tag_used": f"{metric_name}_tag",
                    "filed": f"{metric_name}_filed",
                }
            )
    
    if not metric_dfs:
        logger.warning(f"{ticker} (CIK {cik}): No XBRL data extracted")
        return None
    
    # Merge all metrics on quarter end date
    # Start with the metric that has the most data points
    sorted_metrics = sorted(metric_dfs.items(), key=lambda x: len(x[1]), reverse=True)
    
    # Use the most populated metric as the base
    base_name, base_df = sorted_metrics[0]
    result = base_df.copy()
    
    for metric_name, metric_df in sorted_metrics[1:]:
        # Only merge the value and tag columns (fy/fp come from base)
        merge_cols = ["end", metric_name]
        if f"{metric_name}_tag" in metric_df.columns:
            merge_cols.append(f"{metric_name}_tag")
        if f"{metric_name}_filed" in metric_df.columns:
            merge_cols.append(f"{metric_name}_filed")
        
        result = result.merge(
            metric_df[merge_cols],
            on="end",
            how="outer",
        )
    
    if result.empty:
        return None

    filed_cols = [c for c in result.columns if c.endswith("_filed")]
    if filed_cols:
        result["filing_date"] = result[filed_cols].max(axis=1)
        result = result.drop(columns=filed_cols)
    
    # Fill fy/fp from any available source for rows added via outer joins
    if "fy" in result.columns:
        result["fy"] = result["fy"].ffill().bfill()
    if "fp" in result.columns:
        result["fp"] = result["fp"].ffill().bfill()
    
    # Add company identifiers
    result.insert(0, "ticker", ticker)
    result.insert(1, "cik", cik)
    result.insert(2, "entity_name", entity_name)
    
    # Rename 'end' to 'quarter_end' for clarity
    result = result.rename(columns={"end": "quarter_end"})
    
    # Sort by date
    result = result.sort_values("quarter_end").reset_index(drop=True)
    
    # Compute derived raw metrics that need multiple base values
    # Gross Profit = Revenue - Cost of Revenue (if not directly available)
    if "gross_profit" not in result.columns or result["gross_profit"].isna().all():
        if "revenue" in result.columns and "cost_of_revenue" in result.columns:
            result["gross_profit"] = result["revenue"] - result["cost_of_revenue"]
    
    # Total Debt = Long-term debt + Short-term debt
    if "total_debt" not in result.columns or result["total_debt"].isna().all():
        ltd = result.get("long_term_debt")
        std = result.get("short_term_debt")
        if ltd is None:
            ltd = pd.Series(np.nan, index=result.index)
        if std is None:
            std = pd.Series(np.nan, index=result.index)
        result["total_debt"] = ltd.fillna(0) + std.fillna(0)
        # If both are NaN, make total_debt NaN too
        both_na = ltd.isna() & std.isna()
        result.loc[both_na, "total_debt"] = np.nan
    
    # EBITDA = Operating Income + D&A
    if "operating_income" in result.columns:
        da = result.get("depreciation_amortization", pd.Series(dtype=float))
        result["ebitda"] = result["operating_income"] + da.fillna(0)
        # If operating income is NaN, EBITDA should be NaN too
        result.loc[result["operating_income"].isna(), "ebitda"] = np.nan
    
    # Free Cash Flow = Operating Cash Flow - CapEx
    if "operating_cash_flow" in result.columns and "capital_expenditures" in result.columns:
        # CapEx is typically reported as positive in XBRL, so we subtract
        result["free_cash_flow"] = result["operating_cash_flow"] - result["capital_expenditures"].abs()
    
    # Drop internal tag tracking columns from output
    tag_cols = [c for c in result.columns if c.endswith("_tag")]
    result = result.drop(columns=tag_cols, errors="ignore")
    
    # Drop the 'dei' duplicate shares column
    if "shares_outstanding_dei" in result.columns:
        if "shares_outstanding" not in result.columns or result["shares_outstanding"].isna().all():
            result["shares_outstanding"] = result["shares_outstanding_dei"]
        result = result.drop(columns=["shares_outstanding_dei"], errors="ignore")

    # Drop rows that only carried a cover-page share count (no financial data)
    id_cols = {"ticker", "cik", "entity_name", "quarter_end", "fy", "fp", "filing_date"}
    value_cols = [c for c in result.columns if c not in id_cols]
    if value_cols:
        result = result.dropna(subset=value_cols, how="all").reset_index(drop=True)
    
    logger.info(
        f"{ticker}: Extracted {len(result)} quarters, "
        f"{result.columns.tolist()[:8]}..."
    )
    
    return result
