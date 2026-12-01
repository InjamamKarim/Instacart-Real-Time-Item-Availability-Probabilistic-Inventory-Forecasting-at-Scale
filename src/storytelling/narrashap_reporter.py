"""Narrashap offline plain-language narrative generator (zero API cost)."""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.config import FEATURE_DISPLAY_NAMES
from src.xai.decomposer import PredictionExplanation


def generate_item_narrative(exp: PredictionExplanation, audience: str = "executive") -> str:
    """Generate a faithful, plain-language executive narrative from G-T-R + SHAP."""
    final_pct = round(exp.p_final * 100)
    base_pct = round(exp.p_G * 100)
    t_pts = round(exp.delta_T * 100)
    r_pts = round(exp.delta_R * 100)

    # Layer 1: General baseline
    parts = [
        f"Item `{exp.item_store_id}` ({exp.category}, {exp.serving_tier} tier) is predicted **{final_pct}% available**.",
        f"The biggest baseline anchor was the typical found rate for this product ({exp.g_scope}, n={exp.g_sample_size}), which set the General baseline at {base_pct}%.",
    ]

    # Layer 2: Trending delta
    if t_pts > 0:
        parts.append(f"Recent trending signals added +{t_pts} percentage points.")
    elif t_pts < 0:
        parts.append(f"Recent trending signals pulled the score down by {t_pts} percentage points.")
    else:
        parts.append("Recent trending signals held steady (0 percentage point shift).")

    # Top within-Trending driver
    if exp.top_trending_drivers:
        top_feat, top_val, top_shap = exp.top_trending_drivers[0]
        disp = FEATURE_DISPLAY_NAMES.get(top_feat, top_feat)
        parts.append(f"Within the Trending layer, the top driver was {disp} (value={top_val:.2f}, SHAP={top_shap:+.3f}).")

    # Layer 3: Real-Time signal + Restocking CDF
    if exp.last_observed_status == 0 and exp.hours_since_last_signal < 48.0:
        cdf_pct = round(exp.restock_cdf_prob * 100)
        parts.append(
            f"A shopper reported it out of stock {exp.hours_since_last_signal:.1f} hours ago "
            f"(Real-Time shift {r_pts:+d} pts; category restocking CDF estimates {cdf_pct}% chance of restock by now)."
        )
    elif exp.last_observed_status == 1 and exp.hours_since_last_signal < 24.0:
        parts.append(
            f"A shopper found this item {exp.hours_since_last_signal:.1f} hours ago "
            f"(Real-Time boost {r_pts:+d} pts)."
        )

    # Sparse-data confidence audit
    if exp.low_confidence_flag:
        parts.append(
            f"Note: low confidence ({exp.confidence_score:.2f}) due to sparse signals "
            f"(General baseline accounts for {exp.p_G_shap_share:.0%} of Trending attribution)."
        )

    # Operational instruction
    if exp.operational_action == "TRUST_SCORE_IN_STOCK":
        parts.append("Recommendation: **Trust the score** — likely available on shelf.")
    elif exp.operational_action == "SEND_SHOPPER_TO_VERIFY":
        parts.append("Recommendation: **Send a shopper to verify** before promising it to a customer.")
    else:
        parts.append("Recommendation: **Show a low-stock badge** and pre-prompt replacement options.")

    return " ".join(parts)


def generate_monthly_category_report(
    scored_test: pd.DataFrame,
    explanations: List[PredictionExplanation],
    output_path: Path,
) -> Path:
    """Write a monthly category narrative report using offline template narratives."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Monthly Category Availability Narrative Report",
        "",
        "Generated offline with zero API cost using G-T-R hierarchical decomposition + Narrashap templates.",
        "",
    ]

    # Category summary table
    cat_summary = (
        scored_test.groupby("category")
        .agg(
            n_obs=("found", "count"),
            empirical_found_rate=("found", "mean"),
            mean_predicted_p=("p_final", "mean"),
            rt_override_rate=("rt_override_flag", "mean"),
            mean_confidence=("confidence_score", "mean"),
        )
        .reset_index()
    )
    lines.append("## Category Overview")
    lines.append("")
    cols = list(cat_summary.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, r in cat_summary.iterrows():
        vals = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("## Sample Item-Store Executive Narratives")
    lines.append("")

    for exp in explanations[:12]:
        lines.append(f"- {generate_item_narrative(exp, audience='executive')}")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path
