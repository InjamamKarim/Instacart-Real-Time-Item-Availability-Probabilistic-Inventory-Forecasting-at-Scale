"""Trending (T) XGBoost Model: quantifies deviations from the General baseline."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import GTRConfig, TRENDING_FEATURE_COLS


class TrendingModel:
    """XGBoost classifier anchored on `p_G` to learn trending deviations."""

    def __init__(self, cfg: GTRConfig, feature_cols: Optional[List[str]] = None) -> None:
        self.cfg = cfg
        self.feature_cols = feature_cols or list(TRENDING_FEATURE_COLS)
        # Monotone constraint: p_G (+1) must positively anchor availability
        constraints = {col: 1 if col == "p_G" else 0 for col in self.feature_cols}
        self.model = XGBClassifier(
            n_estimators=240,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=10,
            reg_lambda=2.0,
            reg_alpha=0.5,
            monotone_constraints=constraints,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=cfg.random_seed,
            n_jobs=4,
        )
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame, target_col: str = "found") -> "TrendingModel":
        """Fit Trending XGBoost on engineered deviation features."""
        X = train_df[self.feature_cols]
        y = train_df[target_col].to_numpy(dtype=np.int32)
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba_gt(self, df: pd.DataFrame) -> np.ndarray:
        """Return uncalibrated G+T probability p_GT."""
        if not self.is_fitted:
            raise RuntimeError("TrendingModel must be fitted before calling predict_proba_gt.")
        X = df[self.feature_cols]
        return self.model.predict_proba(X)[:, 1]

    def predict_with_delta(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return p_G, p_GT, and delta_T = p_GT - p_G."""
        p_g = df["p_G"].to_numpy(dtype=np.float64)
        p_gt = self.predict_proba_gt(df)
        delta_t = p_gt - p_g
        return {"p_G": p_g, "p_GT": p_gt, "delta_T": delta_t}

    def feature_importances(self) -> pd.DataFrame:
        """Return sorted feature importances."""
        imp = self.model.feature_importances_
        return (
            pd.DataFrame({"feature": self.feature_cols, "importance": imp})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
