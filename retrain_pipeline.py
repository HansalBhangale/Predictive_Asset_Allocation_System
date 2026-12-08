#!/usr/bin/env python
"""
Automated Quarterly Continual Retraining Pipeline (Expanding Window).

Appends a new purged walk-forward fold to the Fundamental and/or Technical
WalkForwardEnsemble models when newly matured labels are available, validates
via a Champion-Challenger cross-sectional Rank IC gate, archives the previous
model, and logs run metrics to output/retrain_history.jsonl.

Supports --bootstrap-if-missing so clean CI runners can initialize a champion
ensemble via purged walk-forward CV on their first run.

Usage:
    python retrain_pipeline.py --dry-run
    python retrain_pipeline.py --model both --min-ic 0.02 --bootstrap-if-missing
    python retrain_pipeline.py --model fundamental --force
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sp500_ml.ensemble import WalkForwardEnsemble
from sp500_ml.evaluation import winsorize_target_returns
from sp500_ml.features import get_feature_columns as get_fund_feature_columns
from sp500_ml.model_lgbm import LightGBMModel
from sp500_ml.splitting import _compute_obs_and_label_end_dates, walk_forward_cv

MODEL_CONFIGS = {
    "fundamental": {
        "ensemble_path": Path("output/model_1y_ensemble.pkl"),
        "data_paths": [Path("output/preprocessed_data.csv")],
        "archive_dir": Path("output/archive"),
        "eval_target_col": "excess_return_1y",
        "train_target_col": "excess_return_1y_rank",
        "horizon_months": 12,
        "gap_quarters": 4,
    },
    "technical": {
        "ensemble_path": Path("output_technical/model_1y_ensemble.pkl"),
        "data_paths": [
            Path("output_technical/technical_features_preprocessed.csv"),
            Path("output_technical/technical_features.csv"),
        ],
        "archive_dir": Path("output_technical/archive"),
        "eval_target_col": "excess_return_3m",
        "train_target_col": "excess_return_3m_rank",
        "horizon_months": 3,
        "gap_quarters": 1,
    },
}

HISTORY_LOG_PATH = Path("output/retrain_history.jsonl")


def resolve_data_path(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def _build_technical_dataset_if_needed() -> pd.DataFrame:
    """Compute technical features and 3M targets from daily_prices_all.csv."""
    from sp500_technical.features import compute_all_features_vectorized
    from sp500_technical.preprocessing import (
        clip_outliers,
        compute_3m_forward_targets,
        compute_cross_sectional_features,
        compute_sector_zscores,
    )

    daily_path = Path("daily_prices_all.csv")
    if not daily_path.exists():
        raise FileNotFoundError(
            "daily_prices_all.csv not found; cannot build technical dataset or 3M targets."
        )

    fund_path = resolve_data_path(
        [Path("output/preprocessed_data.csv"), Path("sp500_fundamental_dataset.csv")]
    )
    sector_map: Dict[str, str] = {}
    if fund_path is not None:
        fund_df = pd.read_csv(fund_path, usecols=["ticker", "sector"]).drop_duplicates()
        sector_map = dict(zip(fund_df["ticker"], fund_df["sector"]))

    all_daily = pd.read_csv(daily_path, parse_dates=["date"])
    daily_data = {
        ticker: grp.sort_values("date").reset_index(drop=True)
        for ticker, grp in all_daily.groupby("ticker")
    }
    spy_daily = daily_data.get("SPY")
    if spy_daily is None:
        raise ValueError("SPY data missing from daily_prices_all.csv")

    max_date = spy_daily["date"].max()
    quarter_dates = pd.date_range("2007-03-31", max_date, freq="QE")
    targets_3m = compute_3m_forward_targets(
        daily_data, spy_daily, quarter_dates, horizon_days=63
    )

    existing_path = resolve_data_path(MODEL_CONFIGS["technical"]["data_paths"])
    if existing_path is not None:
        tech_df = pd.read_csv(existing_path)
        tech_df["quarter_end"] = pd.to_datetime(tech_df["quarter_end"])
    else:
        tech_df = compute_all_features_vectorized(
            daily_data, spy_daily, quarter_dates, sector_map
        )
        tech_df = clip_outliers(tech_df)
        tech_df = compute_sector_zscores(tech_df)
        tech_df = compute_cross_sectional_features(tech_df)
        out_path = Path("output_technical/technical_features.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tech_df.to_csv(out_path, index=False)

    if "excess_return_3m" in tech_df.columns and "excess_return_3m_rank" in tech_df.columns:
        return tech_df

    targets_3m["quarter_end"] = pd.to_datetime(targets_3m["quarter_end"])
    merged = tech_df.drop(
        columns=[c for c in ["excess_return_3m", "excess_return_3m_rank"] if c in tech_df.columns]
    ).merge(
        targets_3m[["ticker", "quarter_end", "excess_return_3m", "excess_return_3m_rank"]],
        on=["ticker", "quarter_end"],
        how="inner",
    )
    return merged


def load_model_dataset(model_name: str, eval_target_col: str, train_target_col: str) -> Tuple[pd.DataFrame, str]:
    """Load the panel dataset and ensure both raw and rank targets are attached."""
    if model_name == "technical":
        df = _build_technical_dataset_if_needed()
        source = str(resolve_data_path(MODEL_CONFIGS["technical"]["data_paths"]) or "daily_prices_all.csv")
        return df, source

    data_path = resolve_data_path(MODEL_CONFIGS[model_name]["data_paths"])
    if data_path is None:
        raise FileNotFoundError(f"Panel dataset not found for {model_name}.")

    df = pd.read_csv(data_path)
    if eval_target_col not in df.columns:
        raise ValueError(f"Target column '{eval_target_col}' not found in {data_path}.")

    if train_target_col not in df.columns:
        cal_q = pd.to_datetime(df["quarter_end"]).dt.to_period("Q")
        df[train_target_col] = df.groupby(cal_q)[eval_target_col].rank(pct=True, method="average")

    return df, str(data_path)


def compute_rank_ic_and_spread(
    df: pd.DataFrame, preds: np.ndarray, eval_target_col: str
) -> Tuple[float, float]:
    """
    Compute mean quarterly cross-sectional Spearman Rank IC and
    Top-Decile minus Bottom-Decile return spread.
    """
    eval_df = pd.DataFrame({
        "cal_q": pd.to_datetime(df["quarter_end"]).dt.to_period("Q"),
        "pred": np.asarray(preds, dtype=float),
        "target": df[eval_target_col].values,
    }).dropna()

    ics = []
    spreads = []
    for _, grp in eval_df.groupby("cal_q"):
        if len(grp) < 20 or grp["pred"].nunique() < 2:
            continue
        ic = grp["pred"].corr(grp["target"], method="spearman")
        if pd.notna(ic):
            ics.append(float(ic))

        target = winsorize_target_returns(grp, "target")
        q90 = grp["pred"].quantile(0.90)
        q10 = grp["pred"].quantile(0.10)
        top_ret = target[grp["pred"] >= q90].mean()
        bot_ret = target[grp["pred"] <= q10].mean()
        if pd.notna(top_ret) and pd.notna(bot_ret):
            spreads.append(float(top_ret - bot_ret))

    mean_ic = float(np.mean(ics)) if ics else float("nan")
    mean_spread = float(np.mean(spreads)) if spreads else float("nan")
    return mean_ic, mean_spread


def prepare_expanding_split(
    df: pd.DataFrame,
    eval_target_col: str,
    train_target_col: str,
    horizon_months: int = 12,
    val_quarters: int = 4,
    min_stocks_per_quarter: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, str, int]:
    """
    Split matured data into an expanding training window and a recent
    validation window with exact label_end_date purging.
    """
    matured = df.copy()
    matured["quarter_end"] = pd.to_datetime(matured["quarter_end"])
    matured = matured.dropna(subset=[eval_target_col, train_target_col]).sort_values("quarter_end")

    obs_date, label_end = _compute_obs_and_label_end_dates(
        matured, horizon_months=horizon_months
    )
    cal_q = obs_date.dt.to_period("Q")

    q_counts = cal_q.value_counts()
    full_quarters = sorted(q_counts[q_counts >= min_stocks_per_quarter].index)

    min_required = val_quarters + max(1, int(np.ceil(horizon_months / 3.0))) + 8
    if len(full_quarters) < min_required:
        raise ValueError(
            f"Not enough full matured quarters ({len(full_quarters)} found, need >= {min_required})."
        )

    val_periods = full_quarters[-val_quarters:]
    val_start_dt = val_periods[0].start_time.normalize()

    train_mask = (obs_date < val_start_dt) & (label_end < val_start_dt)
    val_mask = cal_q.isin(val_periods)
    n_purged = int(((obs_date < val_start_dt) & ~train_mask).sum())

    train_df = matured[train_mask].copy()
    val_df = matured[val_mask].copy()

    train_period = f"{cal_q[train_mask].min()}-{cal_q[train_mask].max()}"
    val_period = f"{val_periods[0]}-{val_periods[-1]}"
    return train_df, val_df, train_period, val_period, n_purged


def bootstrap_champion(
    model_name: str,
    df: pd.DataFrame,
    eval_target_col: str,
    train_target_col: str,
    horizon_months: int,
    gap_quarters: int,
    min_ic: float,
    dry_run: bool,
) -> Dict:
    """Initialize a champion ensemble from scratch using purged walk-forward CV."""
    from sp500_technical.preprocessing import get_feature_columns as get_tech_feature_columns

    cfg = MODEL_CONFIGS[model_name]
    ens_path: Path = cfg["ensemble_path"]

    if model_name == "technical":
        feature_cols = get_tech_feature_columns(df)
    else:
        feature_cols = get_fund_feature_columns(df)

    print(f"  No existing champion at {ens_path} — bootstrapping via purged walk-forward CV...")
    fold_results, ensemble = walk_forward_cv(
        df,
        feature_cols,
        train_target_col,
        eval_target_col,
        n_splits=5,
        gap=gap_quarters,
        build_ensemble=True,
        horizon_months=horizon_months,
    )

    holdout = getattr(ensemble, "holdout_metrics", None) or {}
    gate_ic = holdout.get("mean_quarterly_rank_ic")
    if gate_ic is None:
        gate_ic = holdout.get("spearman")
    passed = gate_ic is not None and pd.notna(gate_ic) and float(gate_ic) >= min_ic

    if passed and not dry_run:
        ens_path.parent.mkdir(parents=True, exist_ok=True)
        ensemble.save(str(ens_path))
        status = "bootstrapped"
        print(f"  RESULT: BOOTSTRAPPED champion -> {ens_path} (Holdout Mean Qtr Rank IC={gate_ic:+.4f})")
    elif passed and dry_run:
        status = "dry_run_bootstrap_passed"
        print(f"  RESULT: Bootstrap PASSED gate (dry-run; Holdout Mean Qtr Rank IC={gate_ic:+.4f})")
    else:
        status = "bootstrap_rejected_gate"
        print(f"  RESULT: Bootstrap REJECTED (Holdout Mean Qtr Rank IC={gate_ic} < {min_ic:.3f})")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "status": status,
        "dry_run": dry_run,
        "challenger_folds": ensemble.n_folds,
        "challenger_ic": round(float(gate_ic), 5) if gate_ic is not None and pd.notna(gate_ic) else None,
        "holdout_period": holdout.get("period"),
        "n_folds_evaluated": len(fold_results),
    }

    if not dry_run:
        HISTORY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return record


def retrain_single_model(
    model_name: str,
    target_override: Optional[str] = None,
    min_ic: float = 0.02,
    max_ic_drop: float = 0.015,
    dry_run: bool = False,
    force: bool = False,
    bootstrap_if_missing: bool = False,
) -> Dict:
    """Run expanding-window fold addition + Champion-Challenger Rank IC gate."""
    cfg = MODEL_CONFIGS[model_name]
    ens_path: Path = cfg["ensemble_path"]
    eval_target_col = target_override or cfg["eval_target_col"]
    train_target_col = f"{eval_target_col}_rank" if target_override else cfg["train_target_col"]
    horizon_months = cfg["horizon_months"]
    gap_quarters = cfg["gap_quarters"]

    print("\n" + "=" * 76)
    print(f" CONTINUAL RETRAINING: {model_name.upper()} ({'DRY RUN' if dry_run else 'LIVE'})")
    print("=" * 76)

    df, data_source = load_model_dataset(model_name, eval_target_col, train_target_col)

    if not ens_path.exists():
        if bootstrap_if_missing:
            return bootstrap_champion(
                model_name=model_name,
                df=df,
                eval_target_col=eval_target_col,
                train_target_col=train_target_col,
                horizon_months=horizon_months,
                gap_quarters=gap_quarters,
                min_ic=min_ic,
                dry_run=dry_run,
            )
        raise FileNotFoundError(
            f"Champion ensemble not found: {ens_path}. Pass --bootstrap-if-missing to initialize."
        )

    champion = WalkForwardEnsemble.load(str(ens_path))
    feature_cols = champion.feature_names_
    if not feature_cols:
        raise ValueError(f"Champion ensemble {ens_path} has no feature_names_.")

    missing_feats = [f for f in feature_cols if f not in df.columns]
    if missing_feats:
        raise ValueError(
            f"Missing {len(missing_feats)} features in {data_source}: {missing_feats[:5]}"
        )

    train_df, val_df, train_period, val_period, n_purged = prepare_expanding_split(
        df,
        eval_target_col=eval_target_col,
        train_target_col=train_target_col,
        horizon_months=horizon_months,
    )
    last_val_period = champion.folds_[-1].get("val_years", "") if champion.folds_ else ""

    print(f"  Data source:      {data_source} ({len(df):,} rows)")
    print(f"  Targets:          train='{train_target_col}' | eval='{eval_target_col}' (horizon={horizon_months}m)")
    print(f"  Champion folds:   {champion.n_folds} (latest val='{last_val_period}')")
    print(
        f"  Candidate split:  train={train_period} ({len(train_df):,} rows, purged={n_purged}) | "
        f"val={val_period} ({len(val_df):,} rows)"
    )

    if last_val_period == val_period and not force:
        print(f"  SKIPPED: Latest fold already covers val='{val_period}'. Use --force to override.")
        return {
            "model": model_name,
            "status": "skipped_up_to_date",
            "val_period": val_period,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # Train-only winsorization + median imputation (matches sp500_ml/splitting.py)
    X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X_val = val_df[feature_cols].replace([np.inf, -np.inf], np.nan)

    lower_q = X_train.quantile(0.01)
    upper_q = X_train.quantile(0.99)
    X_train = X_train.clip(lower=lower_q, upper=upper_q, axis=1)
    X_val = X_val.clip(lower=lower_q, upper=upper_q, axis=1)

    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_val = X_val.fillna(medians)

    y_train = train_df[train_target_col]
    y_val = val_df[train_target_col]

    # Train new fold model on rank target for scale-consistent ensembling
    new_fold_model = LightGBMModel(target_col=train_target_col)
    new_fold_model.fit(X_train, y_train, X_val=X_val, y_val=y_val, tune=False)

    # Build Challenger ensemble
    challenger = copy.deepcopy(champion)
    challenger.add_fold(
        model=new_fold_model,
        medians=medians,
        feature_cols=feature_cols,
        train_years=train_period,
        val_years=val_period,
    )

    # Champion vs. Challenger Rank IC gate on latest matured validation window
    champ_preds = champion.predict(val_df)
    chall_preds = challenger.predict(val_df)

    champ_ic, champ_spread = compute_rank_ic_and_spread(val_df, champ_preds, eval_target_col)
    chall_ic, chall_spread = compute_rank_ic_and_spread(val_df, chall_preds, eval_target_col)

    print("\n  --- CHAMPION vs CHALLENGER GATE (Mean Quarterly Rank IC) ---")
    print(f"  Champion   ({champion.n_folds} folds): Rank IC = {champ_ic:+.4f} | Top-Bot Spread = {champ_spread:+.2%}")
    print(f"  Challenger ({challenger.n_folds} folds): Rank IC = {chall_ic:+.4f} | Top-Bot Spread = {chall_spread:+.2%}")

    passed_floor = pd.notna(chall_ic) and (chall_ic >= min_ic)
    passed_delta = pd.notna(champ_ic) and (chall_ic >= (champ_ic - max_ic_drop))
    promoted = bool(passed_floor and passed_delta)

    if promoted:
        if dry_run:
            status = "dry_run_passed"
            print("  RESULT: PASSED gate (dry-run — no files overwritten).")
        else:
            archive_dir: Path = cfg["archive_dir"]
            archive_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            archive_path = archive_dir / f"{ens_path.stem}_{stamp}.pkl"
            shutil.copy2(ens_path, archive_path)
            challenger.save(str(ens_path))
            status = "promoted"
            print(f"  RESULT: PROMOTED Challenger -> {ens_path} (backup: {archive_path})")
    else:
        status = "rejected_gate"
        print(
            f"  RESULT: REJECTED (floor >= {min_ic:.3f}: {passed_floor}, "
            f"drop <= {max_ic_drop:.3f}: {passed_delta}). Champion kept."
        )

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "status": status,
        "dry_run": dry_run,
        "train_period": train_period,
        "val_period": val_period,
        "n_purged": n_purged,
        "champion_folds": champion.n_folds,
        "challenger_folds": challenger.n_folds,
        "champion_ic": round(champ_ic, 5) if pd.notna(champ_ic) else None,
        "challenger_ic": round(chall_ic, 5) if pd.notna(chall_ic) else None,
        "champion_spread": round(champ_spread, 5) if pd.notna(champ_spread) else None,
        "challenger_spread": round(chall_spread, 5) if pd.notna(chall_spread) else None,
    }

    if not dry_run:
        HISTORY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(HISTORY_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Quarterly Expanding-Window Retraining Pipeline")
    parser.add_argument(
        "--model",
        choices=["fundamental", "technical", "both"],
        default="both",
        help="Which ensemble(s) to retrain (default: both)",
    )
    parser.add_argument(
        "--target",
        default=None,
        help="Optional target override (default: excess_return_1y for fundamental, excess_return_3m for technical)",
    )
    parser.add_argument("--min-ic", type=float, default=0.02, help="Minimum validation Rank IC to promote")
    parser.add_argument("--max-ic-drop", type=float, default=0.015, help="Max allowed IC drop vs Champion")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate gate without overwriting .pkl files")
    parser.add_argument("--force", action="store_true", help="Retrain even if val_period matches latest fold")
    parser.add_argument(
        "--bootstrap-if-missing",
        action="store_true",
        help="Bootstrap champion via purged walk-forward CV if .pkl does not exist yet",
    )
    args = parser.parse_args()

    targets = ["fundamental", "technical"] if args.model == "both" else [args.model]
    records: List[Dict] = []
    had_error = False

    for name in targets:
        try:
            rec = retrain_single_model(
                model_name=name,
                target_override=args.target,
                min_ic=args.min_ic,
                max_ic_drop=args.max_ic_drop,
                dry_run=args.dry_run,
                force=args.force,
                bootstrap_if_missing=args.bootstrap_if_missing,
            )
            records.append(rec)
        except Exception as exc:
            had_error = True
            print(f"  ERROR retraining {name}: {exc}", file=sys.stderr)
            records.append({"model": name, "status": "error", "error": str(exc)})

    promoted_any = any(r.get("status") in {"promoted", "bootstrapped"} for r in records)

    summary_path = Path("output/retrain_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "promoted_any": promoted_any,
                "had_error": had_error,
                "records": records,
            },
            f,
            indent=2,
        )

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"promoted={'true' if promoted_any else 'false'}\n")

    return 1 if had_error else 0


if __name__ == "__main__":
    sys.exit(main())