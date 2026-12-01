"""Feature engineering for Trending (deviation) and Real-Time (post-hoc) layers."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import GTRConfig


class FeatureEngineer:
    """Computes causal trailing found-rate deltas and last-signal metadata."""

    WINDOWS_HOURS = {
        "12h": 12.0,
        "3d": 72.0,
        "7d": 168.0,
        "14d": 336.0,
        "30d": 720.0,
    }

    def __init__(self, cfg: GTRConfig) -> None:
        self.cfg = cfg
        self._item_hours: Dict[str, np.ndarray] = {}
        self._item_prefix_found: Dict[str, np.ndarray] = {}
        self._item_found_vals: Dict[str, np.ndarray] = {}

    def fit(self, history_obs: pd.DataFrame) -> "FeatureEngineer":
        """Index causal observation history per item-store."""
        self._item_hours.clear()
        self._item_prefix_found.clear()
        self._item_found_vals.clear()

        df_sorted = history_obs.sort_values("hour_offset")
        for item_id, grp in df_sorted.groupby("item_store_id", sort=False):
            hrs = grp["hour_offset"].to_numpy(dtype=np.float64)
            fnd = grp["found"].to_numpy(dtype=np.float64)
            self._item_hours[str(item_id)] = hrs
            self._item_found_vals[str(item_id)] = fnd
            self._item_prefix_found[str(item_id)] = np.concatenate([[0.0], np.cumsum(fnd)])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add Trending deviation features and Real-Time post-hoc features to `df`."""
        if "p_G" not in df.columns:
            raise ValueError("DataFrame must include 'p_G' from GeneralBaseline before feature engineering.")

        n = len(df)
        item_ids = df["item_store_id"].to_numpy()
        hours = df["hour_offset"].to_numpy(dtype=np.float64)
        p_g = df["p_G"].to_numpy(dtype=np.float64)

        deltas: Dict[str, np.ndarray] = {
            f"delta_found_{name}": np.zeros(n, dtype=np.float64)
            for name in self.WINDOWS_HOURS
        }
        hours_since_last = np.full(n, 9999.0, dtype=np.float64)
        last_status = np.full(n, -1, dtype=np.int8)

        shrink_k = 5.0

        for i in range(n):
            iid = str(item_ids[i])
            hrs = self._item_hours.get(iid)
            if hrs is None:
                continue
            t = hours[i]
            right = int(np.searchsorted(hrs, t, side="left"))
            if right == 0:
                continue

            # Real-Time last-signal state (not passed to XGBoost!)
            hours_since_last[i] = float(t - hrs[right - 1])
            last_status[i] = int(self._item_found_vals[iid][right - 1])

            prefix = self._item_prefix_found[iid]
            base = p_g[i]

            for name, w_h in self.WINDOWS_HOURS.items():
                left = int(np.searchsorted(hrs, t - w_h, side="left"))
                cnt = right - left
                if cnt > 0:
                    rate = (prefix[right] - prefix[left]) / cnt
                    weight = cnt / (cnt + shrink_k)
                    deltas[f"delta_found_{name}"][i] = weight * (rate - base)

        out = df.copy()
        for col, arr in deltas.items():
            out[col] = arr

        # Cyclical time features
        hod = out["hour_of_day"].to_numpy(dtype=np.float64)
        dow = out["dow"].to_numpy(dtype=np.float64)
        out["hour_sin"] = np.sin(2.0 * np.pi * hod / 24.0)
        out["hour_cos"] = np.cos(2.0 * np.pi * hod / 24.0)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        # Real-time post-hoc columns
        out["hours_since_last_signal"] = hours_since_last
        out["last_observed_status"] = last_status

        # Stratified serving tier
        tiers = np.where(
            hours_since_last <= self.cfg.head_max_hours,
            "head",
            np.where(hours_since_last <= self.cfg.torso_max_hours, "torso", "tail"),
        )
        out["serving_tier"] = tiers
        return out
