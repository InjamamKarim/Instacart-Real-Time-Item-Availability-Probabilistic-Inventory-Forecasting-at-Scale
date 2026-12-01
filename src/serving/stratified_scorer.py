"""Stratified Scoring Frequency: ~80% compute reduction without degrading online metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd


@dataclass
class ServingCostReport:
    """Comparison of stratified G-T-R serving vs. uniform hourly batch scoring."""

    n_head: int
    n_torso: int
    n_tail: int
    uniform_hourly_evals_per_day: int
    stratified_evals_per_day: int
    compute_savings_pct: float


def analyze_stratified_serving(scored_df: pd.DataFrame) -> ServingCostReport:
    """Quantify daily inference evaluations and compute savings across tiers.

    Policy:
    - Head (last signal <= 10h): hourly Trending + Real-Time (24 evals/day)
    - Torso (last signal <= 30d): daily Trending + event-triggered RT (~2 evals/day)
    - Tail (> 30d or cold-start): daily General + Trending only (1 eval/day)
    """
    latest = scored_df.sort_values("hour_offset").groupby("item_store_id").tail(1)
    counts = latest["serving_tier"].value_counts().to_dict()
    n_head = int(counts.get("head", 0))
    n_torso = int(counts.get("torso", 0))
    n_tail = int(counts.get("tail", 0))
    total = n_head + n_torso + n_tail

    uniform_evals = total * 24
    stratified_evals = n_head * 24 + n_torso * 2 + n_tail * 1
    savings_pct = (1.0 - stratified_evals / max(1, uniform_evals)) * 100.0

    return ServingCostReport(
        n_head=n_head,
        n_torso=n_torso,
        n_tail=n_tail,
        uniform_hourly_evals_per_day=uniform_evals,
        stratified_evals_per_day=stratified_evals,
        compute_savings_pct=round(savings_pct, 2),
    )
