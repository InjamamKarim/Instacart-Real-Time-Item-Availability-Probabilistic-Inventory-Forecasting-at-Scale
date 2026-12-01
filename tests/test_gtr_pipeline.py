"""Unit and integration tests for the G-T-R Probabilistic Availability System."""

import numpy as np
import pandas as pd

from src.config import GTRConfig
from src.data.splits import create_sparse_splits
from src.data.synthetic_generator import generate_synthetic_data
from src.features.engineering import FeatureEngineer
from src.models.calibration import ProbabilityCalibrator
from src.models.general_baseline import GeneralBaseline
from src.models.realtime_fusion import RealTimeFusion, RestockCDF
from src.models.trending_model import TrendingModel
from src.monitoring.monitor import run_monitoring_checks
from src.storytelling.narrashap_reporter import generate_item_narrative
from src.storytelling.xains_auditor import grade_extraction
from src.xai.decomposer import HierarchicalDecomposer


def _small_cfg() -> GTRConfig:
    return GTRConfig(n_skus=40, n_stores=4, n_areas=2, history_days=90, train_end_day=60, cal_end_day=75, test_end_day=90)


def test_sparse_splits_no_cold_start_leakage():
    cfg = _small_cfg()
    ds = generate_synthetic_data(cfg)
    splits = create_sparse_splits(ds.observations, ds.item_stores, cfg)

    train_ids = set(splits.train_obs["item_store_id"].unique())
    cal_ids = set(splits.cal_obs["item_store_id"].unique())
    cold_ids = set(splits.test_cold_obs["item_store_id"].unique())

    assert len(train_ids & cold_ids) == 0
    assert len(cal_ids & cold_ids) == 0
    assert splits.train_obs["day"].max() < cfg.train_end_day
    assert splits.cal_obs["day"].min() >= cfg.train_end_day
    assert splits.test_all_obs["day"].min() >= cfg.cal_end_day


def test_general_baseline_adaptive_scope():
    cfg = _small_cfg()
    ds = generate_synthetic_data(cfg)
    splits = create_sparse_splits(ds.observations, ds.item_stores, cfg)

    g = GeneralBaseline(cfg).fit(splits.train_obs)
    cold_scored = g.score_dataframe(splits.test_cold_obs)

    assert cold_scored["p_G"].between(0.01, 0.99).all()
    # Cold-start items must never use store_7d since they have no store history
    assert not (cold_scored["g_scope"] == "store_7d").any()


def test_realtime_fusion_restock_cdf_behavior():
    cfg = _small_cfg()
    restock_df = pd.DataFrame(
        {
            "category": ["Produce"] * 20,
            "restock_hours": np.linspace(0.5, 4.0, 20),
        }
    )
    cdf = RestockCDF().fit(restock_df)
    assert cdf.query_cdf("Produce", 0.25) < cdf.query_cdf("Produce", 3.5)

    rt = RealTimeFusion(cfg, cdf)
    df = pd.DataFrame(
        {
            "hours_since_last_signal": [0.5, 3.8],
            "last_observed_status": [0, 0],
            "category": ["Produce", "Produce"],
            "retailer_reported_level": ["unknown", "unknown"],
            "g_sample_size": [20, 20],
        }
    )
    fused = rt.fuse(df, np.array([0.80, 0.80]))
    # At 0.5h (low restock CDF), OOS pulls score down more than at 3.8h (high restock CDF)
    assert fused.loc[0, "p_final"] < fused.loc[1, "p_final"]


def test_xai_narrative_faithfulness_and_monitoring():
    cfg = _small_cfg()
    ds = generate_synthetic_data(cfg)
    splits = create_sparse_splits(ds.observations, ds.item_stores, cfg)

    g = GeneralBaseline(cfg).fit(splits.train_obs)
    tr_g = g.score_dataframe(splits.train_obs)
    fe = FeatureEngineer(cfg).fit(splits.train_obs)
    tr_f = fe.transform(tr_g)

    tm = TrendingModel(cfg).fit(tr_f)
    cal_g = g.score_dataframe(splits.cal_obs)
    cal_f = fe.transform(cal_g)
    cal = ProbabilityCalibrator().fit(tm.predict_proba_gt(cal_f), cal_f["found"].to_numpy())

    cdf = RestockCDF().fit(ds.restock_events[ds.restock_events["oos_day"] < cfg.train_end_day])
    rt = RealTimeFusion(cfg, cdf)
    scored = rt.fuse(cal_f.head(20), cal.transform(tm.predict_proba_gt(cal_f.head(20))))

    decomp = HierarchicalDecomposer(cfg, tm)
    exps = decomp.explain_rows(scored)
    audits = [grade_extraction(generate_item_narrative(e), e) for e in exps]
    mean_faith = float(np.mean([a.faithfulness_score for a in audits]))
    assert mean_faith >= 0.90

    # Corrupted narrative should score lower
    bad_audit = grade_extraction("This item is 10% available. Recommendation: panic.", exps[0])
    assert bad_audit.faithfulness_score < audits[0].faithfulness_score

    # Monitoring alerts trigger on degraded Brier
    alerts_bad = run_monitoring_checks(scored, baseline_brier=0.01, narrative_faithfulness_mean=0.75, cfg=cfg)
    status_map = {a.check_name: a.status for a in alerts_bad}
    assert status_map["brier_relative_degradation"] == "ALERT"
    assert status_map["narrative_faithfulness_score"] == "ALERT"
