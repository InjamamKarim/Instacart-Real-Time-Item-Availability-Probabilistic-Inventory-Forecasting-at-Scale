"""Calibration-first evaluation hierarchy (Brier, ECE, reliability, PR-AUC)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def reliability_diagram_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Return bin-level mean predicted probability, empirical found rate, and counts."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if b == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            rows.append(
                {
                    "bin_mid": float((lo + hi) / 2.0),
                    "mean_pred": float(y_prob[mask].mean()),
                    "empirical_rate": float(y_true[mask].mean()),
                    "count": cnt,
                }
            )
    return pd.DataFrame(rows)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    low_stock_thresh: float = 0.60,
) -> Dict[str, float]:
    """Compute calibration-first metrics + operational-threshold precision/recall."""
    if len(y_true) == 0:
        return {"n": 0, "brier_score": np.nan, "ece": np.nan, "pr_auc": np.nan}

    brier = float(brier_score_loss(y_true, y_prob))
    ece = expected_calibration_error(y_true, y_prob, n_bins=10)
    pr_auc = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else np.nan

    # Operational threshold: low-stock badge triggers when p < low_stock_thresh (OOS detection)
    y_oos = (1 - y_true).astype(int)
    pred_low_stock = (y_prob < low_stock_thresh).astype(int)
    oos_prec = float(precision_score(y_oos, pred_low_stock, zero_division=0))
    oos_rec = float(recall_score(y_oos, pred_low_stock, zero_division=0))

    return {
        "n": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 4),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "pr_auc": round(pr_auc, 5) if not np.isnan(pr_auc) else np.nan,
        "low_stock_precision": round(oos_prec, 4),
        "low_stock_recall": round(oos_rec, 4),
    }


def evaluate_hierarchy(
    test_warm: pd.DataFrame,
    test_cold: pd.DataFrame,
    low_stock_thresh: float = 0.60,
) -> pd.DataFrame:
    """Evaluate G, G+T (calibrated), and G+T+R across warm, cold-start, and frequency tiers."""
    rows: List[Dict] = []

    all_df = pd.concat([test_warm.assign(split="warm"), test_cold.assign(split="cold_start")], ignore_index=True)

    segments = [
        ("overall", all_df),
        ("warm", test_warm),
        ("cold_start_tail", test_cold),
    ]
    for tier in ["head", "torso", "tail"]:
        sub = all_df[all_df["serving_tier"] == tier]
        if len(sub) > 0:
            segments.append((f"tier_{tier}", sub))

    for seg_name, seg_df in segments:
        y = seg_df["found"].to_numpy(dtype=np.int32)
        for model_col, label in [("p_G", "G_baseline"), ("p_GT_cal", "GT_calibrated"), ("p_final", "GTR_full")]:
            m = evaluate_predictions(y, seg_df[model_col].to_numpy(dtype=np.float64), low_stock_thresh)
            m["segment"] = seg_name
            m["layer"] = label
            rows.append(m)

    cols = [
        "segment",
        "layer",
        "n",
        "positive_rate",
        "brier_score",
        "ece",
        "pr_auc",
        "low_stock_precision",
        "low_stock_recall",
    ]
    return pd.DataFrame(rows)[cols]


def plot_reliability_by_tier(
    scored_test: pd.DataFrame,
    output_path: Path,
    prob_col: str = "p_final",
) -> Path:
    """Generate reliability diagrams stratified by item frequency tier (head/torso/tail)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    tiers = ["head", "torso", "tail"]

    for ax, tier in zip(axes, tiers):
        sub = scored_test[scored_test["serving_tier"] == tier]
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
        if len(sub) > 0:
            y = sub["found"].to_numpy(dtype=np.int32)
            p = sub[prob_col].to_numpy(dtype=np.float64)
            rel = reliability_diagram_data(y, p, n_bins=10)
            ece = expected_calibration_error(y, p)
            brier = brier_score_loss(y, p)
            ax.plot(rel["mean_pred"], rel["empirical_rate"], "o-", color="#1f77b4", lw=2, label=f"G-T-R (ECE={ece:.3f})")
            ax.set_title(f"{tier.upper()} (n={len(sub):,}, Brier={brier:.3f})")
        else:
            ax.set_title(f"{tier.upper()} (n=0)")
        ax.set_xlabel("Predicted availability probability")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", fontsize=8)

    axes[0].set_ylabel("Empirical found rate")
    fig.suptitle("Reliability Diagrams by Item-Frequency Tier (G-T-R)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
