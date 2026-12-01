"""Real-Time (R) Signal-Fusion Layer & Restocking-Time CDF Lookup."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.config import GTRConfig


class RestockCDF:
    """Empirical restocking-time CDF learned per category from historical OOS->Found events."""

    HOURS_GRID = np.array(
        [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0],
        dtype=np.float64,
    )

    def __init__(self) -> None:
        self.cdfs: Dict[str, np.ndarray] = {}
        self.global_cdf: np.ndarray = np.linspace(0.05, 0.99, len(self.HOURS_GRID))
        self.p75_hours: Dict[str, float] = {}

    def fit(self, restock_events: pd.DataFrame) -> "RestockCDF":
        """Fit empirical CDFs on training restock durations."""
        if len(restock_events) > 0:
            all_durs = np.sort(restock_events["restock_hours"].to_numpy(dtype=np.float64))
            self.global_cdf = np.searchsorted(all_durs, self.HOURS_GRID, side="right") / len(all_durs)

            for cat, grp in restock_events.groupby("category"):
                durs = np.sort(grp["restock_hours"].to_numpy(dtype=np.float64))
                if len(durs) >= 10:
                    cdf_vals = np.searchsorted(durs, self.HOURS_GRID, side="right") / len(durs)
                else:
                    cdf_vals = self.global_cdf.copy()
                self.cdfs[str(cat)] = cdf_vals
                self.p75_hours[str(cat)] = float(np.percentile(durs, 75))
        return self

    def query_cdf(self, category: str, hours_elapsed: float) -> float:
        """Return P(restocked within `hours_elapsed` | category)."""
        if hours_elapsed <= 0:
            return 0.0
        cdf_arr = self.cdfs.get(category, self.global_cdf)
        return float(np.interp(hours_elapsed, self.HOURS_GRID, cdf_arr))

    def to_dataframe(self) -> pd.DataFrame:
        """Export restocking-time CDF lookup table for the feature store."""
        rows = []
        for cat, cdf_arr in sorted(self.cdfs.items()):
            row = {"category": cat, "p75_restock_hours": self.p75_hours.get(cat, np.nan)}
            for h, val in zip(self.HOURS_GRID, cdf_arr):
                row[f"cdf_{h:g}h"] = round(float(val), 4)
            rows.append(row)
        return pd.DataFrame(rows)


class RealTimeFusion:
    """Post-hoc probabilistic fusion of calibrated G+T score with fresh shopper signals."""

    def __init__(self, cfg: GTRConfig, restock_cdf: RestockCDF) -> None:
        self.cfg = cfg
        self.restock_cdf = restock_cdf

    def fuse(
        self,
        df: pd.DataFrame,
        p_gt_cal: np.ndarray,
    ) -> pd.DataFrame:
        """Compute p_final, delta_R, restock_cdf_prob, confidence_score, and override flag."""
        n = len(df)
        p_final = np.empty(n, dtype=np.float64)
        delta_r = np.empty(n, dtype=np.float64)
        cdf_probs = np.empty(n, dtype=np.float64)
        conf_scores = np.empty(n, dtype=np.float64)

        hrs_since = df["hours_since_last_signal"].to_numpy(dtype=np.float64)
        last_status = df["last_observed_status"].to_numpy(dtype=np.int8)
        cats = df["category"].to_numpy()
        retailer_lvl = df["retailer_reported_level"].to_numpy()
        n_eff = df["g_sample_size"].to_numpy(dtype=np.float64)

        k_req = float(self.cfg.min_sample_k)

        for i in range(n):
            base_p = float(p_gt_cal[i])
            dt = float(hrs_since[i])
            status = int(last_status[i])
            cat = str(cats[i])

            p_fused = base_p
            cdf_val = 1.0

            if status == 0 and dt < 48.0:
                # Last signal was NOT FOUND: modulate OOS penalty by restocking-time CDF
                cdf_val = self.restock_cdf.query_cdf(cat, dt)
                p_post_oos = cdf_val * base_p + (1.0 - cdf_val) * 0.05
                recency_gate = float(np.exp(-dt / 8.0)) * 0.80
                p_fused = (1.0 - recency_gate) * base_p + recency_gate * p_post_oos
            elif status == 1 and dt < 24.0:
                # Last signal was FOUND: gentle boost toward 0.96 with fast decay
                w_found = float(np.exp(-dt / 3.0)) * 0.22
                p_fused = base_p + w_found * (0.96 - base_p)

            # Retailer inventory auxiliary adjustment
            rlvl = str(retailer_lvl[i])
            if rlvl == "high":
                p_fused += 0.02
            elif rlvl == "low":
                p_fused -= 0.03
            elif rlvl == "oos":
                p_fused -= 0.06

            p_fused = float(np.clip(p_fused, 0.01, 0.99))
            p_final[i] = p_fused
            delta_r[i] = p_fused - base_p
            cdf_probs[i] = cdf_val

            # Confidence score from sample size K and recency
            sample_conf = n_eff[i] / (n_eff[i] + k_req)
            recency_conf = float(np.exp(-min(dt, 240.0) / 24.0))
            conf_scores[i] = float(np.clip(0.55 * sample_conf + 0.45 * recency_conf, 0.05, 0.99))

        out = df.copy()
        out["p_GT_cal"] = p_gt_cal
        out["p_final"] = p_final
        out["delta_R"] = delta_r
        out["restock_cdf_prob"] = cdf_probs
        out["confidence_score"] = conf_scores
        out["rt_override_flag"] = np.abs(delta_r) >= 0.08
        return out
