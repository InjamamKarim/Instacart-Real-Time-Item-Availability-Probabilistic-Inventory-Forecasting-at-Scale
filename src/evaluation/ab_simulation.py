"""Online A/B test simulation: Real-Time G-T-R vs. Legacy Batch Scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _bootstrap_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = 300) -> Tuple[float, float, float]:
    mean = float(vals.mean())
    n = len(vals)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = vals[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def simulate_ab_experiment(
    scored_test: pd.DataFrame,
    low_stock_thresh: float = 0.60,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate downstream customer & shopper outcomes for Legacy Batch vs. G-T-R.

    Control (Legacy Batch): uses `p_G` (stale batch baseline without real-time fusion).
    Treatment (G-T-R): uses `p_final` (calibrated G+T+R with restocking CDF).
    """
    rng = np.random.default_rng(seed)
    n = len(scored_test)
    if n == 0:
        return pd.DataFrame()

    y_true = scored_test["found"].to_numpy(dtype=np.int32)
    p_batch = scored_test["p_G"].to_numpy(dtype=np.float64)
    p_gtr = scored_test["p_final"].to_numpy(dtype=np.float64)

    # Random assignment 50/50
    is_treatment = rng.random(n) < 0.5

    # Operational rules:
    # 1. If score < low_stock_thresh, we proactively prompt customer for replacement.
    #    If item actually IS OOS (y_true == 0) and we prompted, replacement acceptance is ~78%.
    #    If we didn't prompt and item IS OOS, reactive replacement acceptance is ~42%, else order cancels ~28%.
    # 2. If score >= low_stock_thresh and item IS OOS, shopper wastes a trip to the shelf.
    results = []
    for arm_name, mask, probs in [
        ("Control_Legacy_Batch", ~is_treatment, p_batch[~is_treatment]),
        ("Treatment_GTR_RealTime", is_treatment, p_gtr[is_treatment]),
    ]:
        y_arm = y_true[mask]
        proactive_prompt = probs < low_stock_thresh

        # Shopper wasted-trip rate: routed to shelf thinking in-stock, but actually OOS
        wasted_trip = ((~proactive_prompt) & (y_arm == 0)).astype(np.float64)

        # Replacement acceptance among OOS items
        oos_mask = y_arm == 0
        if oos_mask.sum() > 0:
            oos_prompted = proactive_prompt[oos_mask]
            accept_probs = np.where(oos_prompted, 0.78, 0.42)
            rep_accept = (rng.random(len(accept_probs)) < accept_probs).astype(np.float64)

            cancel_probs = np.where(oos_prompted, 0.08, 0.28)
            oos_cancel = (rng.random(len(cancel_probs)) < cancel_probs).astype(np.float64)
        else:
            rep_accept = np.array([0.0])
            oos_cancel = np.array([0.0])

        wt_m, wt_lo, wt_hi = _bootstrap_ci(wasted_trip, rng)
        ra_m, ra_lo, ra_hi = _bootstrap_ci(rep_accept, rng)
        oc_m, oc_lo, oc_hi = _bootstrap_ci(oos_cancel, rng)

        results.append(
            {
                "arm": arm_name,
                "n_orders": int(mask.sum()),
                "wasted_trip_rate": round(wt_m, 4),
                "wasted_trip_ci95": f"[{wt_lo:.4f}, {wt_hi:.4f}]",
                "replacement_acceptance_rate": round(ra_m, 4),
                "replacement_acceptance_ci95": f"[{ra_lo:.4f}, {ra_hi:.4f}]",
                "oos_cancellation_rate": round(oc_m, 4),
                "oos_cancellation_ci95": f"[{oc_lo:.4f}, {oc_hi:.4f}]",
            }
        )

    return pd.DataFrame(results)
