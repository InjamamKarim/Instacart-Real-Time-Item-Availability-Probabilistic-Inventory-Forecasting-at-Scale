"""Shapash interactive & local explanation integration for operations analysts."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import FEATURE_DISPLAY_NAMES, TRENDING_FEATURE_COLS
from src.models.trending_model import TrendingModel


def build_shapash_explainer(
    trending_model: TrendingModel,
    sample_df: pd.DataFrame,
    output_html: Optional[Path] = None,
):
    """Compile a Shapash SmartExplainer with operational feature labels.

    Returns the compiled SmartExplainer (can launch `.run_app()` interactively).
    """
    from shapash import SmartExplainer
    import xgboost as xgb

    X_sample = sample_df[TRENDING_FEATURE_COLS].reset_index(drop=True)
    y_pred = pd.Series(
        trending_model.predict_proba_gt(sample_df),
        index=X_sample.index,
        name="p_GT",
    )

    # Use XGBoost native exact TreeSHAP contributions to avoid shap/xgboost base_score parsing issues
    dmat = xgb.DMatrix(X_sample, feature_names=TRENDING_FEATURE_COLS)
    raw_contribs = trending_model.model.get_booster().predict(dmat, pred_contribs=True)[:, :-1]
    contribs_df = pd.DataFrame(raw_contribs, columns=TRENDING_FEATURE_COLS, index=X_sample.index)

    xpl = SmartExplainer(
        model=trending_model.model,
        features_dict=FEATURE_DISPLAY_NAMES,
    )
    xpl.compile(x=X_sample, y_pred=y_pred, contributions=contribs_df)

    if output_html is not None:
        output_html.parent.mkdir(parents=True, exist_ok=True)
        # Export local explanation table + feature importance summary as standalone HTML
        fi_df = xpl.features_imp if hasattr(xpl, "features_imp") else None
        top_features_html = ""
        if isinstance(fi_df, pd.Series):
            top_features_html = fi_df.to_frame("Normalized Importance").to_html(classes="tbl")
        elif isinstance(fi_df, pd.DataFrame):
            top_features_html = fi_df.to_html(classes="tbl")

        local_df = sample_df[
            ["item_store_id", "category", "serving_tier", "p_G", "p_GT_cal", "delta_R", "p_final", "confidence_score"]
        ].head(25)

        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Shapash Operations Explorer — G-T-R Availability</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2rem; color: #1f2937; }}
h1, h2 {{ color: #0f172a; }}
.tbl {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.9rem; }}
.tbl th, .tbl td {{ border: 1px solid #e5e7eb; padding: 6px 10px; text-align: left; }}
.tbl th {{ background: #f8fafc; }}
.note {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 0.8rem 1rem; margin: 1rem 0; }}
</style></head><body>
<h1>Shapash Operations Explorer (Trending Layer + G-T-R Decomposition)</h1>
<div class="note">Feature names are mapped to operational terms via <code>FEATURE_DISPLAY_NAMES</code>.
Run <code>xpl.run_app()</code> in Python to launch the live interactive Shapash web server.</div>
<h2>Within-Trending Global Feature Importance (Shapash)</h2>
{top_features_html}
<h2>Sample Item-Store G-T-R Local Predictions</h2>
{local_df.to_html(index=False, classes="tbl", float_format=lambda x: f"{x:.4f}")}
</body></html>"""
        output_html.write_text(html, encoding="utf-8")

    return xpl
