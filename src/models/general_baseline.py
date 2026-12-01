"""General (G) Availability Baseline: Deterministic Hierarchical Empirical Bayes.

Searches from most local and recent data outward until sample size K is reached:
1. Same (item_store_id) over 7 days
2. Same (sku_id, area_id) over 30 days
3. Same (sku_id) nationwide over 180 days
4. Category-level prior fallback
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import GTRConfig


@dataclass
class _HistoryIndex:
    hours: np.ndarray
    prefix_found: np.ndarray


def _build_index(df: pd.DataFrame, key_col: str | list[str]) -> Dict[Tuple, _HistoryIndex]:
    index: Dict[Tuple, _HistoryIndex] = {}
    df_sorted = df.sort_values("hour_offset")
    for key, grp in df_sorted.groupby(key_col, sort=False):
        k = key if isinstance(key, tuple) else (key,)
        hrs = grp["hour_offset"].to_numpy(dtype=np.float64)
        fnd = grp["found"].to_numpy(dtype=np.float64)
        prefix = np.concatenate([[0.0], np.cumsum(fnd)])
        index[k] = _HistoryIndex(hours=hrs, prefix_found=prefix)
    return index


def _window_stats(
    idx: Dict[Tuple, _HistoryIndex],
    key: Tuple,
    t_hour: float,
    window_hours: float,
) -> Tuple[int, float]:
    entry = idx.get(key)
    if entry is None:
        return 0, 0.0
    # Strictly before t_hour to prevent any target leakage
    right = int(np.searchsorted(entry.hours, t_hour, side="left"))
    left = int(np.searchsorted(entry.hours, t_hour - window_hours, side="left"))
    n = right - left
    if n <= 0:
        return 0, 0.0
    found_sum = float(entry.prefix_found[right] - entry.prefix_found[left])
    return n, found_sum


class GeneralBaseline:
    """Deterministic empirical Bayes baseline with adaptive aggregation scope."""

    def __init__(self, cfg: GTRConfig) -> None:
        self.cfg = cfg
        self.global_prior: float = 0.80
        self.category_priors: Dict[str, float] = {}
        self._store_idx: Dict[Tuple, _HistoryIndex] = {}
        self._area_idx: Dict[Tuple, _HistoryIndex] = {}
        self._nat_idx: Dict[Tuple, _HistoryIndex] = {}

    def fit(self, history_obs: pd.DataFrame) -> "GeneralBaseline":
        """Build causal lookup indices from historical observations."""
        self.global_prior = float(history_obs["found"].mean()) if len(history_obs) else 0.80
        self.category_priors = (
            history_obs.groupby("category")["found"].mean().to_dict()
            if len(history_obs)
            else {}
        )
        self._store_idx = _build_index(history_obs, "item_store_id")
        self._area_idx = _build_index(history_obs, ["sku_id", "area_id"])
        self._nat_idx = _build_index(history_obs, "sku_id")
        return self

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute causal p_G, scope used, and effective sample size for every row."""
        k_req = self.cfg.min_sample_k
        alpha = self.cfg.prior_strength_alpha
        w_store = self.cfg.store_window_days * 24.0
        w_area = self.cfg.area_window_days * 24.0
        w_nat = self.cfg.national_window_days * 24.0

        n_rows = len(df)
        p_g = np.empty(n_rows, dtype=np.float64)
        scopes = np.empty(n_rows, dtype=object)
        n_eff = np.empty(n_rows, dtype=np.int32)

        item_ids = df["item_store_id"].to_numpy()
        sku_ids = df["sku_id"].to_numpy()
        area_ids = df["area_id"].to_numpy()
        cats = df["category"].to_numpy()
        hours = df["hour_offset"].to_numpy(dtype=np.float64)

        for i in range(n_rows):
            t = hours[i]
            prior = self.category_priors.get(cats[i], self.global_prior)

            n_s, f_s = _window_stats(self._store_idx, (item_ids[i],), t, w_store)
            if n_s >= k_req:
                p_g[i] = (f_s + alpha * prior) / (n_s + alpha)
                scopes[i] = "store_7d"
                n_eff[i] = n_s
                continue

            n_a, f_a = _window_stats(self._area_idx, (sku_ids[i], area_ids[i]), t, w_area)
            if n_a >= k_req:
                p_g[i] = (f_a + alpha * prior) / (n_a + alpha)
                scopes[i] = "area_30d"
                n_eff[i] = n_a
                continue

            n_n, f_n = _window_stats(self._nat_idx, (sku_ids[i],), t, w_nat)
            if n_n >= k_req:
                p_g[i] = (f_n + alpha * prior) / (n_n + alpha)
                scopes[i] = "national_180d"
                n_eff[i] = n_n
                continue

            # Partial local/national blend with category prior
            n_best, f_best = (n_s, f_s) if n_s > 0 else ((n_a, f_a) if n_a > 0 else (n_n, f_n))
            p_g[i] = (f_best + alpha * prior) / (n_best + alpha)
            scopes[i] = "category_prior"
            n_eff[i] = n_best

        out = df.copy()
        out["p_G"] = np.clip(p_g, 0.01, 0.99)
        out["g_scope"] = scopes
        out["g_sample_size"] = n_eff
        return out

    def build_snapshot_table(self, item_stores: pd.DataFrame, reference_hour: float) -> pd.DataFrame:
        """Build item-store level General availability baseline table for feature store."""
        snap = item_stores[["item_store_id", "sku_id", "store_id", "area_id", "category"]].copy()
        snap["hour_offset"] = float(reference_hour)
        return self.score_dataframe(snap)
