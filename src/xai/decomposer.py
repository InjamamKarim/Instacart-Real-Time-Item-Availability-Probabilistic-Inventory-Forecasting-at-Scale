"""Component-level G-T-R decomposition, within-Trending SHAP, tail audit, and stability."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from src.config import FEATURE_DISPLAY_NAMES, GTRConfig, TRENDING_FEATURE_COLS
from src.models.trending_model import TrendingModel


@dataclass
class PredictionExplanation:
    """Two-level explanation: (1) G vs T vs R layer decomposition, (2) within-T SHAP."""

    item_store_id: str
    category: str
    serving_tier: str
    p_G: float
    delta_T: float
    delta_R: float
    p_final: float
    confidence_score: float
    low_confidence_flag: bool
    operational_action: str
    g_scope: str
    g_sample_size: int
    hours_since_last_signal: float
    last_observed_status: int
    restock_cdf_prob: float
    p_G_shap_share: float
    top_trending_drivers: List[Tuple[str, float, float]]
    shap_contributions: Dict[str, float]

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["top_trending_drivers"] = [
            {"feature": f, "display_name": FEATURE_DISPLAY_NAMES.get(f, f), "value": v, "shap": s}
            for f, v, s in self.top_trending_drivers
        ]
        return d


def determine_operational_action(p_final: float, confidence_score: float, cfg: GTRConfig) -> str:
    """Translate calibrated probability + confidence into an operational instruction."""
    if p_final < cfg.low_stock_badge_threshold:
        return "SHOW_LOW_STOCK_BADGE_AND_PRE_PROMPT_REPLACEMENT"
    if confidence_score < cfg.low_confidence_threshold or p_final < cfg.verify_threshold:
        return "SEND_SHOPPER_TO_VERIFY"
    return "TRUST_SCORE_IN_STOCK"


class HierarchicalDecomposer:
    """Computes G-T-R decomposition and within-Trending SHAP attributions."""

    def __init__(self, cfg: GTRConfig, trending_model: TrendingModel) -> None:
        self.cfg = cfg
        self.trending_model = trending_model
        self.booster = trending_model.model.get_booster()
        self.feature_cols = trending_model.feature_cols

    def compute_shap_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Return exact TreeSHAP values of shape (n_samples, n_features) in log-odds space."""
        X = df[self.feature_cols]
        dmat = xgb.DMatrix(X, feature_names=self.feature_cols)
        contribs = self.booster.predict(dmat, pred_contribs=True)
        # Last column is bias/expected_value; return feature attributions
        return np.asarray(contribs[:, :-1], dtype=np.float64)

    def explain_rows(self, scored_df: pd.DataFrame) -> List[PredictionExplanation]:
        """Generate structured G-T-R + SHAP explanations for every row in `scored_df`."""
        if len(scored_df) == 0:
            return []
        shap_mat = self.compute_shap_matrix(scored_df)
        explanations: List[PredictionExplanation] = []

        p_g_idx = self.feature_cols.index("p_G")

        for i, row in enumerate(scored_df.itertuples(index=False)):
            sv = shap_mat[i]
            abs_sum = float(np.abs(sv).sum()) + 1e-9
            p_g_share = float(abs(sv[p_g_idx]) / abs_sum)

            shap_dict = {col: round(float(sv[j]), 5) for j, col in enumerate(self.feature_cols)}

            # Top 4 within-Trending drivers excluding p_G if non-p_G drivers exist, or overall
            order = np.argsort(np.abs(sv))[::-1][:4]
            top_drivers = [
                (
                    self.feature_cols[j],
                    round(float(getattr(row, self.feature_cols[j])), 4),
                    round(float(sv[j]), 5),
                )
                for j in order
            ]

            p_gt_cal = float(row.p_GT_cal)
            p_g = float(row.p_G)
            delta_t = p_gt_cal - p_g
            delta_r = float(row.delta_R)
            p_final = float(row.p_final)
            conf = float(row.confidence_score)

            explanations.append(
                PredictionExplanation(
                    item_store_id=str(row.item_store_id),
                    category=str(row.category),
                    serving_tier=str(row.serving_tier),
                    p_G=round(p_g, 4),
                    delta_T=round(delta_t, 4),
                    delta_R=round(delta_r, 4),
                    p_final=round(p_final, 4),
                    confidence_score=round(conf, 4),
                    low_confidence_flag=bool(conf < self.cfg.low_confidence_threshold),
                    operational_action=determine_operational_action(p_final, conf, self.cfg),
                    g_scope=str(row.g_scope),
                    g_sample_size=int(row.g_sample_size),
                    hours_since_last_signal=round(float(row.hours_since_last_signal), 2),
                    last_observed_status=int(row.last_observed_status),
                    restock_cdf_prob=round(float(row.restock_cdf_prob), 4),
                    p_G_shap_share=round(p_g_share, 4),
                    top_trending_drivers=top_drivers,
                    shap_contributions=shap_dict,
                )
            )
        return explanations

    def audit_tail_items(self, scored_test: pd.DataFrame, n_items: int = 100) -> List[PredictionExplanation]:
        """Freeze and audit `n_items` tail-item explanations for sparse-signal behavior."""
        tail_df = scored_test[scored_test["serving_tier"] == "tail"]
        if len(tail_df) < n_items:
            # Supplement with lowest sample-size torso/cold items if tail rows < 100
            extra = scored_test.sort_values(["g_sample_size", "hours_since_last_signal"], ascending=[True, False])
            sample_df = extra.head(n_items)
        else:
            sample_df = tail_df.sample(n=n_items, random_state=self.cfg.random_seed)
        return self.explain_rows(sample_df.reset_index(drop=True))

    def measure_streaming_stability(self, scored_test: pd.DataFrame, top_n_items: int = 15) -> Dict[str, float]:
        """Monitor Spearman rank correlation of SHAP values across consecutive updates for head items."""
        head_df = scored_test[scored_test["serving_tier"] == "head"].sort_values(["item_store_id", "hour_offset"])
        if len(head_df) == 0:
            return {"mean_spearman_rho": 1.0, "min_spearman_rho": 1.0, "n_transitions": 0}

        counts = head_df["item_store_id"].value_counts()
        eligible = counts[counts >= 3].head(top_n_items).index.tolist()
        if not eligible:
            return {"mean_spearman_rho": 1.0, "min_spearman_rho": 1.0, "n_transitions": 0}

        sub = head_df[head_df["item_store_id"].isin(eligible)].reset_index(drop=True)
        shap_mat = self.compute_shap_matrix(sub)

        rhos: List[float] = []
        for iid, grp in sub.groupby("item_store_id", sort=False):
            idxs = grp.index.to_numpy()
            for k in range(len(idxs) - 1):
                rho, _ = spearmanr(shap_mat[idxs[k]], shap_mat[idxs[k + 1]])
                if not np.isnan(rho):
                    rhos.append(float(rho))

        if not rhos:
            return {"mean_spearman_rho": 1.0, "min_spearman_rho": 1.0, "n_transitions": 0}

        return {
            "mean_spearman_rho": round(float(np.mean(rhos)), 4),
            "min_spearman_rho": round(float(np.min(rhos)), 4),
            "n_transitions": len(rhos),
        }
