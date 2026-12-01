"""Monitoring contract: Brier drift, tier ECE drift, RT override ceiling, and narrative faithfulness."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import pandas as pd

from src.config import GTRConfig
from src.evaluation.metrics import evaluate_predictions


@dataclass
class MonitorAlert:
    """Single monitoring check result."""

    check_name: str
    observed_value: float
    threshold: float
    status: str  # "OK" or "ALERT"
    message: str


def run_monitoring_checks(
    scored_test: pd.DataFrame,
    baseline_brier: float,
    narrative_faithfulness_mean: float,
    cfg: GTRConfig,
) -> List[MonitorAlert]:
    """Evaluate all 4 production monitoring contract rules."""
    alerts: List[MonitorAlert] = []
    y_all = scored_test["found"].to_numpy()
    p_all = scored_test["p_final"].to_numpy()

    # (a) Brier score degradation beyond 10% relative threshold
    current_brier = float(evaluate_predictions(y_all, p_all, cfg.low_stock_badge_threshold)["brier_score"])
    rel_deg = (current_brier - baseline_brier) / max(1e-6, baseline_brier)
    alerts.append(
        MonitorAlert(
            check_name="brier_relative_degradation",
            observed_value=round(rel_deg, 4),
            threshold=cfg.max_brier_degradation_rel,
            status="ALERT" if rel_deg > cfg.max_brier_degradation_rel else "OK",
            message=f"Current Brier={current_brier:.4f} vs baseline={baseline_brier:.4f} (rel change {rel_deg:+.1%})",
        )
    )

    # (b) Calibration drift (ECE) in any item-frequency tier
    for tier in ["head", "torso", "tail"]:
        sub = scored_test[scored_test["serving_tier"] == tier]
        if len(sub) == 0:
            continue
        m = evaluate_predictions(sub["found"].to_numpy(), sub["p_final"].to_numpy(), cfg.low_stock_badge_threshold)
        ece = float(m["ece"])
        alerts.append(
            MonitorAlert(
                check_name=f"calibration_drift_{tier}",
                observed_value=round(ece, 4),
                threshold=cfg.max_tier_ece,
                status="ALERT" if ece > cfg.max_tier_ece else "OK",
                message=f"{tier.upper()} tier ECE={ece:.4f} (threshold {cfg.max_tier_ece:.4f})",
            )
        )

    # (c) Real-Time override rate exceeding ceiling (batch model staleness indicator)
    rt_override_rate = float(scored_test["rt_override_flag"].mean()) if len(scored_test) else 0.0
    alerts.append(
        MonitorAlert(
            check_name="realtime_override_rate",
            observed_value=round(rt_override_rate, 4),
            threshold=cfg.max_rt_override_rate,
            status="ALERT" if rt_override_rate > cfg.max_rt_override_rate else "OK",
            message=f"RT override rate={rt_override_rate:.2%} (ceiling {cfg.max_rt_override_rate:.2%})",
        )
    )

    # (d) Narrative faithfulness score dropping below 0.90 on xains audit sample
    alerts.append(
        MonitorAlert(
            check_name="narrative_faithfulness_score",
            observed_value=round(narrative_faithfulness_mean, 4),
            threshold=cfg.min_narrative_faithfulness,
            status="ALERT" if narrative_faithfulness_mean < cfg.min_narrative_faithfulness else "OK",
            message=f"Mean xains faithfulness={narrative_faithfulness_mean:.4f} (min {cfg.min_narrative_faithfulness:.2f})",
        )
    )

    return alerts


def alerts_to_dataframe(alerts: List[MonitorAlert]) -> pd.DataFrame:
    return pd.DataFrame([asdict(a) for a in alerts])
