"""Walk-forward ensemble inference.

Each walk-forward fold trains a LightGBM on an expanding window. Instead of
trusting a single final model whose validation period happens to be COVID
(2020-2021) — a regime nothing in 2007-2019 generalises to — we average
predictions across all folds. The ensemble has the same `.predict(df)`
interface as `LightGBMModel`, so the composite/portfolio path can swap it
in without further changes.

Per-fold storage (handled by `splitting.walk_forward_cv` when
`build_ensemble=True`):

    {
        'model':     LightGBMModel,    # trained on this fold's window
        'medians':   pd.Series,        # per-feature median imputer
        'features':  List[str],        # feature column order at fit time
        'train_years': str,            # diagnostic
        'val_years':   str,
    }
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .model_lgbm import LightGBMModel


class WalkForwardEnsemble:
    """Recency-weighted predictions across N walk-forward fold models."""

    def __init__(self) -> None:
        self.folds_: List[Dict] = []

    # -- construction -------------------------------------------------

    def add_fold(
        self,
        model: LightGBMModel,
        medians: pd.Series,
        feature_cols: List[str],
        train_years: str = "",
        val_years: str = "",
    ) -> None:
        self.folds_.append({
            'model': model,
            'medians': medians,
            'features': list(feature_cols),
            'train_years': train_years,
            'val_years': val_years,
        })

    @property
    def n_folds(self) -> int:
        return len(self.folds_)

    @property
    def feature_names_(self) -> Optional[List[str]]:
        # Most-recent fold has the widest training window → its feature set
        # is the most current. Used for diagnostic display only — predict()
        # uses each fold's own feature list.
        return self.folds_[-1]['features'] if self.folds_ else None

    # -- inference ----------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Recency-weight predictions across folds whose features are present in X."""
        if not self.folds_:
            raise ValueError("Empty ensemble. Add folds first.")

        preds = []
        skipped = 0
        for fold in self.folds_:
            features: List[str] = fold['features']
            medians: pd.Series = fold['medians']

            missing = [f for f in features if f not in X.columns]
            if missing:
                # Fold trained on features that aren't available at inference.
                # Skip rather than fabricate values. If every fold is skipped
                # we error out below.
                skipped += 1
                continue

            X_f = X[features].copy()
            X_f = X_f.replace([np.inf, -np.inf], np.nan)
            X_f = X_f.fillna(medians)
            preds.append(fold['model'].predict(X_f))

        if not preds:
            raise ValueError(
                f"No fold predictions produced — all {len(self.folds_)} folds "
                f"had missing features. Check upstream feature engineering."
            )

        if skipped:
            print(f"  WalkForwardEnsemble: skipped {skipped}/{len(self.folds_)} "
                  f"folds due to missing features.")

        # Exponential recency weights: newer folds get higher weight (decay=0.75)
        n_valid = len(preds)
        raw_w = np.array([0.75 ** (n_valid - 1 - i) for i in range(n_valid)], dtype=float)
        weights = raw_w / raw_w.sum()
        return np.average(preds, axis=0, weights=weights)

    # -- persistence --------------------------------------------------

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({'folds': self.folds_}, p)
        print(f"Saved WalkForwardEnsemble ({self.n_folds} folds) to {p}")

    @classmethod
    def load(cls, path: str) -> 'WalkForwardEnsemble':
        data = joblib.load(path)
        ens = cls()
        for f in data['folds']:
            ens.folds_.append(f)
        return ens
