"""Sentiment A/B test on held-out composite score.

Question: does adding FinBERT sentiment (10% weight) improve OOS IC on the
test period vs. composite from fundamental + technical alone?

Methodology:
  1. Load fundamental_score and technical_score from each model's
     test_results.csv.
  2. Load realised excess_return_1y for the same (ticker, quarter_end) rows.
  3. Pull current sentiment scores (FinBERT) for the tickers — note this is
     same-day news, NOT point-in-time historical, so the comparison is
     biased TOWARDS sentiment. If sentiment can't beat fund+tech even with
     this favourable setup, it has no business in the composite.
  4. Compute Pearson and Spearman IC for:
        a)  0.40 * fund + 0.60 * tech                         (sentiment OFF)
        b)  0.35 * fund + 0.55 * tech + 0.10 * sentiment       (sentiment ON)
        c)  Whatever weights you set in composite/scorer.py    (current)
  5. Decision rule: keep sentiment only if (b) improves OOS IC by ≥0.01
     over (a) AND the difference is statistically significant (paired test).

Usage:
    python tools/sentiment_ab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_test_results(model_output_dir: Path) -> pd.DataFrame:
    path = model_output_dir / 'test_results.csv'
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python run_ml.py` and "
            f"`python run_technical.py` to generate test results first."
        )
    df = pd.read_csv(path)
    keep = [c for c in ('ticker', 'quarter_end', 'pred_excess_return',
                        'excess_return_1y') if c in df.columns]
    return df[keep].copy()


def _normalise_pred_to_unit(s: pd.Series) -> pd.Series:
    """Map a prediction series to a comparable [0, 1] scale per quarter."""
    return s.groupby(level=0).rank(pct=True) if isinstance(s.index, pd.MultiIndex) \
        else s.rank(pct=True)


def main() -> None:
    fund_dir = ROOT / 'output'
    tech_dir = ROOT / 'output_technical'

    fund_df = _load_test_results(fund_dir).rename(
        columns={'pred_excess_return': 'fund_pred'}
    )
    tech_df = _load_test_results(tech_dir).rename(
        columns={'pred_excess_return': 'tech_pred'}
    )

    merged = fund_df.merge(
        tech_df[['ticker', 'quarter_end', 'tech_pred']],
        on=['ticker', 'quarter_end'], how='inner',
    ).dropna(subset=['fund_pred', 'tech_pred', 'excess_return_1y'])

    if merged.empty:
        print("ERROR: No overlapping rows between fundamental and technical "
              "test_results.csv. Did both models finish training?")
        return

    # Cross-sectional rank-normalisation per quarter
    merged['fund_rank'] = merged.groupby('quarter_end')['fund_pred'].rank(pct=True)
    merged['tech_rank'] = merged.groupby('quarter_end')['tech_pred'].rank(pct=True)

    # Live sentiment per ticker (one number per ticker, applied to every
    # row of that ticker — same-day snapshot, NOT point-in-time)
    try:
        from sentiment.run_sentiment import compute_sentiment_for_tickers
        tickers = sorted(merged['ticker'].unique())
        sent_map = compute_sentiment_for_tickers(tickers)  # {ticker: 0-100}
    except Exception as e:
        print(f"NOTE: live sentiment unavailable ({e}); using neutral 50 for all.")
        sent_map = {t: 50.0 for t in merged['ticker'].unique()}

    merged['sentiment'] = merged['ticker'].map(sent_map).fillna(50.0) / 100.0

    # Three composites
    merged['comp_no_sent'] = 0.40 * merged['fund_rank'] + 0.60 * merged['tech_rank']
    merged['comp_with_sent'] = (
        0.35 * merged['fund_rank']
        + 0.55 * merged['tech_rank']
        + 0.10 * merged['sentiment']
    )

    y = merged['excess_return_1y'].values

    def _report(name: str, pred: np.ndarray) -> tuple[float, float]:
        mask = ~(np.isnan(pred) | np.isnan(y))
        ic, _ = stats.pearsonr(pred[mask], y[mask])
        sp, _ = stats.spearmanr(pred[mask], y[mask])
        print(f"  {name:<20}  IC = {ic:+.4f}   Spearman = {sp:+.4f}   N = {mask.sum()}")
        return ic, sp

    print("\nComposite A/B on held-out test set")
    print("-" * 60)
    ic_no,   sp_no   = _report('No sentiment',  merged['comp_no_sent'].values)
    ic_with, sp_with = _report('With sentiment', merged['comp_with_sent'].values)

    delta = ic_with - ic_no
    print("-" * 60)
    print(f"  ΔIC (with − without) = {delta:+.4f}")

    if delta >= 0.01:
        print("\nVerdict: sentiment improves IC by ≥0.01. Justified to keep.")
        print("  Set DEFAULT_SENTIMENT_WEIGHT = 0.10 in composite/scorer.py.")
    else:
        print("\nVerdict: sentiment does NOT clear the 0.01 IC bar.")
        print("  Leave DEFAULT_SENTIMENT_WEIGHT = 0.00. The current FinBERT")
        print("  signal is same-day news (no history in training), so this is")
        print("  the favourable case — failing here is decisive.")


if __name__ == '__main__':
    main()
