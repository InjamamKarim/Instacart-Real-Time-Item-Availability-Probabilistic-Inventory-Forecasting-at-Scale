"""xains-style automated XAI narrative faithfulness auditor (`grade_extraction`).

Checks sign, value, rank, and action fidelity of plain-language narratives
against underlying G-T-R + SHAP attributions at scale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.xai.decomposer import PredictionExplanation


@dataclass
class FaithfulnessAudit:
    """Faithfulness grading result for a single item-store narrative."""

    item_store_id: str
    sign_fidelity: float
    value_fidelity: float
    rank_fidelity: float
    action_fidelity: float
    faithfulness_score: float
    notes: str


def grade_extraction(narrative: str, exp: PredictionExplanation) -> FaithfulnessAudit:
    """Verify that every claim in `narrative` matches `exp`'s G-T-R + SHAP attributions."""
    text = narrative.lower()
    notes: List[str] = []

    # 1. Value fidelity: check final availability % and baseline % appear accurately
    expected_final_pct = round(exp.p_final * 100)
    expected_base_pct = round(exp.p_G * 100)
    pct_matches = [int(m) for m in re.findall(r"(\d{1,3})%", text)]

    val_hits = 0
    if any(abs(p - expected_final_pct) <= 1 for p in pct_matches):
        val_hits += 1
    else:
        notes.append(f"missing final {expected_final_pct}%")

    if any(abs(p - expected_base_pct) <= 1 for p in pct_matches):
        val_hits += 1
    else:
        notes.append(f"missing baseline {expected_base_pct}%")
    value_fidelity = val_hits / 2.0

    # 2. Sign fidelity: check direction of Trending delta_T and Real-Time delta_R
    sign_checks = 0
    sign_total = 0
    if abs(exp.delta_T) >= 0.01:
        sign_total += 1
        if exp.delta_T > 0 and any(w in text for w in ["added", "lifted", "boosted", "+"]):
            sign_checks += 1
        elif exp.delta_T < 0 and any(w in text for w in ["pulled", "reduced", "lowered", "-", "drag"]):
            sign_checks += 1
        else:
            notes.append("delta_T sign mismatch")

    if abs(exp.delta_R) >= 0.01:
        sign_total += 1
        if exp.delta_R > 0 and any(w in text for w in ["boost", "found", "added", "up", "+"]):
            sign_checks += 1
        elif exp.delta_R < 0 and any(w in text for w in ["out of stock", "pulled", "down", "verif", "-"]):
            sign_checks += 1
        else:
            notes.append("delta_R sign mismatch")

    sign_fidelity = (sign_checks / sign_total) if sign_total > 0 else 1.0

    # 3. Rank fidelity: primary layer/driver mentioned
    layer_mags = {
        "general": exp.p_G,
        "trending": abs(exp.delta_T),
        "realtime": abs(exp.delta_R),
    }
    # If p_G dominates or sparse signals, narrative should mention baseline / typical found rate
    if "baseline" in text or "typical found rate" in text:
        rank_fidelity = 1.0
    elif max(layer_mags, key=layer_mags.get) in text:
        rank_fidelity = 1.0
    else:
        rank_fidelity = 0.5
        notes.append("primary driver unclear")

    # 4. Action fidelity: operational instruction matches `exp.operational_action`
    act = exp.operational_action
    if act == "TRUST_SCORE_IN_STOCK" and ("trust" in text or "likely available" in text):
        action_fidelity = 1.0
    elif act == "SEND_SHOPPER_TO_VERIFY" and ("verify" in text or "send a shopper" in text):
        action_fidelity = 1.0
    elif act == "SHOW_LOW_STOCK_BADGE_AND_PRE_PROMPT_REPLACEMENT" and (
        "low-stock" in text or "replacement" in text or "out of stock" in text
    ):
        action_fidelity = 1.0
    else:
        action_fidelity = 0.0
        notes.append(f"action mismatch ({act})")

    overall = 0.30 * value_fidelity + 0.25 * sign_fidelity + 0.20 * rank_fidelity + 0.25 * action_fidelity
    return FaithfulnessAudit(
        item_store_id=exp.item_store_id,
        sign_fidelity=round(sign_fidelity, 3),
        value_fidelity=round(value_fidelity, 3),
        rank_fidelity=round(rank_fidelity, 3),
        action_fidelity=round(action_fidelity, 3),
        faithfulness_score=round(overall, 4),
        notes="; ".join(notes) if notes else "PASS",
    )


def audit_narrative_sample(
    narratives: List[str],
    explanations: List[PredictionExplanation],
) -> pd.DataFrame:
    """Run `grade_extraction` across a sample of item-store narratives."""
    audits = [grade_extraction(n, e).__dict__ for n, e in zip(narratives, explanations)]
    return pd.DataFrame(audits)
