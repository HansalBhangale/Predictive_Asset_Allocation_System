#!/usr/bin/env python
"""
Automated Quarterly Continual Retraining Pipeline (Expanding Window).

Appends a new walk-forward fold to the Fundamental and/or Technical
WalkForwardEnsemble models when new 1-year matured labels are available,
validates via a Champion-Challenger Rank IC gate, archives the previous
model, and logs run metrics to output/retrain_history.jsonl.

Usage:
    python retrain_pipeline.py --dry-run
    python retrain_pipeline.py --model both --min-ic 0.02
    python retrain_pipeline.py --model fundamental --force
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sp500_ml.ensemble import WalkForwardEnsemble
from sp500_ml.evaluation import winsorize_target_returns
from sp500_ml.model_lgbm import LightGBMModel

MODEL_CONFIGS = {
    "fundamental": {
        "ensemble_path": Path("output/model_1y_ensemble.pkl"),
        "data_paths": [Path("output/preprocessed_data.csv")],
        "archive_dir": Path("output/archive"),
    },
    "technical": {
        "ensemble_path": Path("output_technical/model_1y_ensemble.pkl"),
        "data_paths": [
            Path("output_technical/technical_features_preprocessed.csv"),
            Path("output_technical/technical_features.csv"),
        ],
        "archive_dir": Path("output_technical/archive"),
    },
}

HISTORY_LOG_PATH = Path("output/retrain_history.jsonl")


def resolve_data_path(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None

def attach_target_if_missing(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Merge target labels from output/preprocessed_data.csv when not present in df."""
    if target_col in df.columns:
        return df

    label_path = Path("output/preprocessed_data.csv")
    if not label_path.exists():
        raise FileNotFoundError(
            f"Target '{target_col}' missing and fallback label source {label_path} not found."
        )

    labels = pd.read_csv(label_path, usecols=["ticker", "quarter_end", target_col]).dropna(
        subset=[target_col]
    )
    labels["cal_q"] = pd.to_datetime(labels["quarter_end"]).dt.to_period("Q")
    labels = labels.groupby(["ticker", "cal_q"], as_index=False)[target_col].last()

    out = df.copy()
    out["cal_q"] = pd.to_datetime(out["quarter_end"]).dt.to_period("Q")
    out = out.merge(labels, on=["ticker", "cal_q"], how="left").drop(columns=["cal_q"])
    return out


def compute_rank_ic_and_spread(
    df: pd.DataFrame, preds: np.ndarray, target_col: str
) -> Tuple[float, float]:
    """
    Compute mean quarterly cross-sectional Spearman Rank IC and
    Top-Decile minus Bottom-Decile return spread.
    """
    eval_df = pd.DataFrame({
        "cal_q": pd.to_datetime(df["quarter_end"]).dt.to_period("Q"),
        "pred": np.asarray(preds, dtype=float),
        "target": df[target_col].values,
    }).dropna()

    ics = []
    spreads = []
    for _, grp in eval_df.groupby("cal_q"):
        if len(grp) < 20 or grp["pred"].nunique() < 2:
            continue
        ic = grp["pred"].corr(grp["target"], method="spearman")
        if pd.notna(ic):
            ics.append(float(ic))

        # Winsorise the raw return so a single 10x label cannot set the spread.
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
    target_col: str,
    val_quarters: int = 4,
    purge_quarters: int = 4,
    min_stocks_per_quarter: int = 100,
) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """
    Split matured data into an expanding training window and a recent
    validation window (using full calendar quarters) with a 1-year
    purge gap to prevent 1-year forward label overlap.
    """
    matured = df.copy()
    matured["quarter_end"] = pd.to_datetime(matured["quarter_end"])
    matured = matured.dropna(subset=[target_col]).sort_values("quarter_end")
    matured["cal_q"] = matured["quarter_end"].dt.to_period("Q")

    q_counts = matured.groupby("cal_q").size()
    full_quarters = sorted(q_counts[q_counts >= min_stocks_per_quarter].index)

    min_required = val_quarters + purge_quarters + 8
    if len(full_quarters) < min_required:
        raise ValueError(
            f"Not enough full matured quarters ({len(full_quarters)} found, need >= {min_required})."
        )

    val_q = set(full_quarters[-val_quarters:])
    train_cutoff_q = full_quarters[-(val_quarters + purge_quarters)]

    train_df = matured[matured["cal_q"] < train_cutoff_q].drop(columns=["cal_q"]).copy()
    val_df = matured[matured["cal_q"].isin(val_q)].drop(columns=["cal_q"]).copy()

    train_years = (
        f"{train_df['quarter_end'].dt.year.min()}-{train_df['quarter_end'].dt.year.max()}"
    )
    val_years = (
        f"{val_df['quarter_end'].dt.year.min()}-{val_df['quarter_end'].dt.year.max()}"
    )
    return train_df, val_df, train_years, val_years

def retrain_single_model(
    model_name: str,
    target_col: str = "excess_return_1y",
    min_ic: float = 0.02,
    max_ic_drop: float = 0.015,
    dry_run: bool = False,
    force: bool = False,
) -> Dict:
    """Run expanding-window fold addition + Champion-Challenger gate for one model."""
    cfg = MODEL_CONFIGS[model_name]
    ens_path: Path = cfg["ensemble_path"]
    data_path = resolve_data_path(cfg["data_paths"])

    print("\n" + "=" * 76)
    print(f" CONTINUAL RETRAINING: {model_name.upper()} ({'DRY RUN' if dry_run else 'LIVE'})")
    print("=" * 76)

    if not ens_path.exists():
        raise FileNotFoundError(f"Champion ensemble not found: {ens_path}")
    if data_path is None:
        raise FileNotFoundError(f"Panel dataset not found for {model_name}.")

    champion = WalkForwardEnsemble.load(str(ens_path))
    feature_cols = champion.feature_names_
    if not feature_cols:
        raise ValueError(f"Champion ensemble {ens_path} has no feature_names_.")

    df = pd.read_csv(data_path)
    df = attach_target_if_missing(df, target_col)

    missing_feats = [f for f in feature_cols if f not in df.columns]
    if missing_feats:
        raise ValueError(
            f"Missing {len(missing_feats)} features in {data_path}: {missing_feats[:5]}"
        )

    train_df, val_df, train_years, val_years = prepare_expanding_split(df, target_col)
    last_val_years = champion.folds_[-1].get("val_years", "") if champion.folds_ else ""

    print(f"  Data source:      {data_path} ({len(df):,} rows)")
    print(f"  Champion folds:   {champion.n_folds} (latest val_years='{last_val_years}')")
    print(f"  Candidate split:  train={train_years} ({len(train_df):,} rows) | val={val_years} ({len(val_df):,} rows)")

    if last_val_years == val_years and not force:
        print(f"  SKIPPED: Latest fold already covers val_years='{val_years}'. Use --force to override.")
        return {
            "model": model_name,
            "status": "skipped_up_to_date",
            "val_years": val_years,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # Impute using training-fold medians only (zero validation leakage)
    X_train = train_df[feature_cols].replace([np.inf, -np.inf], np.nan)
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    y_train = train_df[target_col]

    X_val = val_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(medians)
    y_val = val_df[target_col]

    # Train new fold model
    new_fold_model = LightGBMModel(target_col=target_col)
    new_fold_model.fit(X_train, y_train, X_val=X_val, y_val=y_val, tune=False)

    # Build Challenger ensemble
    challenger = copy.deepcopy(champion)
    challenger.add_fold(
        model=new_fold_model,
        medians=medians,
        feature_cols=feature_cols,
        train_years=train_years,
        val_years=val_years,
    )

    # Champion vs. Challenger evaluation on latest matured validation window
    champ_preds = champion.predict(val_df)
    chall_preds = challenger.predict(val_df)

    champ_ic, champ_spread = compute_rank_ic_and_spread(val_df, champ_preds, target_col)
    chall_ic, chall_spread = compute_rank_ic_and_spread(val_df, chall_preds, target_col)

    print("\n  --- CHAMPION vs CHALLENGER GATE ---")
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
        "train_years": train_years,
        "val_years": val_years,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Quarterly Expanding-Window Retraining Pipeline")
    parser.add_argument(
        "--model",
        choices=["fundamental", "technical", "both"],
        default="both",
        help="Which ensemble(s) to retrain (default: both)",
    )
    parser.add_argument("--target", default="excess_return_1y", help="Target column name")
    parser.add_argument("--min-ic", type=float, default=0.02, help="Minimum validation Rank IC to promote")
    parser.add_argument("--max-ic-drop", type=float, default=0.015, help="Max allowed IC drop vs Champion")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate gate without overwriting .pkl files")
    parser.add_argument("--force", action="store_true", help="Retrain even if val_years matches latest fold")
    args = parser.parse_args()

    targets = ["fundamental", "technical"] if args.model == "both" else [args.model]
    for name in targets:
        try:
            retrain_single_model(
                model_name=name,
                target_col=args.target,
                min_ic=args.min_ic,
                max_ic_drop=args.max_ic_drop,
                dry_run=args.dry_run,
                force=args.force,
            )
        except Exception as exc:
            print(f"  ERROR retraining {name}: {exc}")


if __name__ == "__main__":
    main()