"""End-to-end G-T-R training, calibration, evaluation, XAI, storytelling, and monitoring."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.config import GTRConfig
from src.data.splits import create_sparse_splits
from src.data.synthetic_generator import generate_synthetic_data
from src.evaluation.ab_simulation import simulate_ab_experiment
from src.evaluation.metrics import evaluate_hierarchy, evaluate_predictions, plot_reliability_by_tier
from src.features.engineering import FeatureEngineer
from src.models.calibration import ProbabilityCalibrator
from src.models.general_baseline import GeneralBaseline
from src.models.realtime_fusion import RealTimeFusion, RestockCDF
from src.models.trending_model import TrendingModel
from src.monitoring.monitor import alerts_to_dataframe, run_monitoring_checks
from src.serving.stratified_scorer import analyze_stratified_serving
from src.storytelling.dstory_report import build_dstory_audit_report
from src.storytelling.narrashap_reporter import generate_item_narrative, generate_monthly_category_report
from src.storytelling.pynarrative_deck import build_quarterly_partner_deck
from src.storytelling.shapash_explorer import build_shapash_explainer
from src.storytelling.xains_auditor import audit_narrative_sample
from src.xai.decomposer import HierarchicalDecomposer


def run_full_pipeline(cfg: GTRConfig | None = None) -> Dict:
    """Execute the complete G-T-R pipeline and persist all deliverables."""
    cfg = cfg or GTRConfig()
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate sparse multi-store dataset & split (temporal + 12% cold-start holdout)
    dataset = generate_synthetic_data(cfg)
    splits = create_sparse_splits(dataset.observations, dataset.item_stores, cfg)

    # 2. General (G) availability baseline (strictly causal on non-cold history)
    train_g = GeneralBaseline(cfg).fit(splits.train_obs)
    train_with_g = train_g.score_dataframe(splits.train_obs)

    cal_history = pd.concat([splits.train_obs, splits.cal_obs], ignore_index=True)
    cal_g = GeneralBaseline(cfg).fit(cal_history)
    cal_with_g = cal_g.score_dataframe(splits.cal_obs)

    # For test, index all warm history up to test_end_day (causal searchsorted excludes >= t)
    all_warm_plus_test = pd.concat([splits.train_obs, splits.cal_obs, splits.test_all_obs], ignore_index=True)
    test_g = GeneralBaseline(cfg).fit(all_warm_plus_test)
    test_warm_with_g = test_g.score_dataframe(splits.test_warm_obs)
    test_cold_with_g = test_g.score_dataframe(splits.test_cold_obs)

    # Save item-store General baseline snapshot table
    g_snapshot = test_g.build_snapshot_table(dataset.item_stores, reference_hour=cfg.test_end_day * 24.0)
    g_snapshot.to_csv(cfg.artifacts_dir / "general_baseline_table.csv", index=False)

    # 3. Feature Engineering (Trending deviations + Real-Time post-hoc metadata)
    fe_train = FeatureEngineer(cfg).fit(splits.train_obs)
    train_feat = fe_train.transform(train_with_g)

    fe_cal = FeatureEngineer(cfg).fit(cal_history)
    cal_feat = fe_cal.transform(cal_with_g)

    fe_test = FeatureEngineer(cfg).fit(all_warm_plus_test)
    test_warm_feat = fe_test.transform(test_warm_with_g)
    test_cold_feat = fe_test.transform(test_cold_with_g)

    # 4. Train Trending (T) XGBoost model
    trending = TrendingModel(cfg).fit(train_feat, target_col="found")
    trending.model.save_model(str(cfg.artifacts_dir / "trending_xgboost.json"))
    feat_imp_df = trending.feature_importances()
    feat_imp_df.to_csv(cfg.artifacts_dir / "trending_feature_importance.csv", index=False)

    # 5. Calibrate Trending output on held-out temporal calibration slice
    p_gt_cal_raw = trending.predict_proba_gt(cal_feat)
    calibrator = ProbabilityCalibrator(method="auto").fit(
        p_gt_cal_raw, cal_feat["found"].to_numpy(dtype=np.int32)
    )
    with open(cfg.artifacts_dir / "calibrator.pkl", "wb") as f:
        pickle.dump(calibrator, f)

    # 6. Learn Restocking-Time CDF from training restock events & apply Real-Time (R) fusion
    train_restock = dataset.restock_events[
        (dataset.restock_events["oos_day"] < cfg.train_end_day)
        & (~dataset.restock_events["item_store_id"].isin(splits.cold_start_item_stores))
    ]
    restock_cdf = RestockCDF().fit(train_restock)
    restock_cdf.to_dataframe().to_csv(cfg.artifacts_dir / "restock_cdf_table.csv", index=False)

    rt_fusion = RealTimeFusion(cfg, restock_cdf)

    cal_scored = rt_fusion.fuse(cal_feat, calibrator.transform(p_gt_cal_raw))
    # Final-stage isotonic calibration on post-RT fused probabilities (fit on cal slice)
    final_calibrator = ProbabilityCalibrator(method="isotonic").fit(
        cal_scored["p_final"].to_numpy(), cal_scored["found"].to_numpy(dtype=np.int32)
    )
    cal_scored["p_final"] = final_calibrator.transform(cal_scored["p_final"].to_numpy())
    cal_scored["delta_R"] = cal_scored["p_final"] - cal_scored["p_GT_cal"]

    test_warm_scored = rt_fusion.fuse(test_warm_feat, calibrator.transform(trending.predict_proba_gt(test_warm_feat)))
    test_warm_scored["p_final"] = final_calibrator.transform(test_warm_scored["p_final"].to_numpy())
    test_warm_scored["delta_R"] = test_warm_scored["p_final"] - test_warm_scored["p_GT_cal"]

    test_cold_scored = rt_fusion.fuse(test_cold_feat, calibrator.transform(trending.predict_proba_gt(test_cold_feat)))
    test_cold_scored["p_final"] = final_calibrator.transform(test_cold_scored["p_final"].to_numpy())
    test_cold_scored["delta_R"] = test_cold_scored["p_final"] - test_cold_scored["p_GT_cal"]

    test_all_scored = pd.concat([test_warm_scored, test_cold_scored], ignore_index=True)

    # 7. Stratified serving cost analysis
    cost_report = analyze_stratified_serving(test_all_scored)

    # 8. Production Evaluation Hierarchy + Reliability Plots + Online A/B Simulation
    eval_df = evaluate_hierarchy(test_warm_scored, test_cold_scored, cfg.low_stock_badge_threshold)
    eval_df.to_csv(cfg.reports_dir / "evaluation_hierarchy.csv", index=False)
    plot_reliability_by_tier(test_all_scored, cfg.reports_dir / "reliability_by_tier.png")

    ab_df = simulate_ab_experiment(test_all_scored, cfg.low_stock_badge_threshold, cfg.random_seed)
    ab_df.to_csv(cfg.reports_dir / "ab_simulation_results.csv", index=False)

    # 9. Explainable AI: Component Decomposition + SHAP + 100 Audited Tail Items + Stability
    decomposer = HierarchicalDecomposer(cfg, trending)
    tail_audits = decomposer.audit_tail_items(test_all_scored, n_items=100)
    with open(cfg.artifacts_dir / "audited_100_tail_explanations.json", "w", encoding="utf-8") as f:
        json.dump([e.to_dict() for e in tail_audits], f, indent=2)

    stability = decomposer.measure_streaming_stability(test_all_scored, top_n_items=15)

    # 10. Advanced Python Storytelling Stack
    sample_exps = decomposer.explain_rows(test_all_scored.head(60).reset_index(drop=True))
    narratives = [generate_item_narrative(e, audience="executive") for e in sample_exps]
    xains_df = audit_narrative_sample(narratives, sample_exps)
    xains_df.to_csv(cfg.reports_dir / "xains_faithfulness_audit.csv", index=False)
    faithfulness_mean = float(xains_df["faithfulness_score"].mean())

    generate_monthly_category_report(test_all_scored, sample_exps, cfg.reports_dir / "monthly_category_narratives.md")
    build_shapash_explainer(trending, test_all_scored.head(200), cfg.reports_dir / "shapash_operations_explorer.html")
    build_quarterly_partner_deck(eval_df, ab_df, test_all_scored, cfg.reports_dir / "quarterly_partner_deck.html")
    build_dstory_audit_report(
        test_all_scored,
        eval_df,
        ab_df,
        feat_imp_df,
        cost_report,
        faithfulness_mean,
        cfg.reports_dir / "retail_partner_audit_report.html",
    )

    # 11. Monitoring Contract
    cal_brier = float(evaluate_predictions(cal_scored["found"].to_numpy(), cal_scored["p_final"].to_numpy())["brier_score"])
    alerts = run_monitoring_checks(test_all_scored, cal_brier, faithfulness_mean, cfg)
    alerts_df = alerts_to_dataframe(alerts)
    alerts_df.to_csv(cfg.reports_dir / "monitoring_alerts.csv", index=False)

    # Save feature-store metadata manifest
    manifest = {
        "n_observations_total": int(len(dataset.observations)),
        "n_train": int(len(train_feat)),
        "n_cal": int(len(cal_feat)),
        "n_test_warm": int(len(test_warm_scored)),
        "n_test_cold_start": int(len(test_cold_scored)),
        "n_cold_start_item_stores": int(len(splits.cold_start_item_stores)),
        "calibration_comparison": calibrator.comparison.__dict__ if calibrator.comparison else {},
        "serving_cost_report": cost_report.__dict__,
        "streaming_shap_stability": stability,
        "xains_faithfulness_mean": round(faithfulness_mean, 4),
    }
    with open(cfg.artifacts_dir / "metadata_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return {
        "manifest": manifest,
        "eval_df": eval_df,
        "ab_df": ab_df,
        "alerts_df": alerts_df,
        "feat_imp_df": feat_imp_df,
    }
