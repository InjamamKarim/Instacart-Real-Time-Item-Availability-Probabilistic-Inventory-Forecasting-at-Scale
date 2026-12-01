"""Central configuration for the G-T-R probabilistic availability system."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class GTRConfig:
    """Configuration parameters for data generation, modeling, serving, and monitoring."""

    random_seed: int = 42

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    artifacts_dir: Path = field(init=False)
    reports_dir: Path = field(init=False)

    # Synthetic catalog & temporal horizon
    n_skus: int = 250
    n_stores: int = 12
    n_areas: int = 4
    history_days: int = 180
    # Split boundaries (in days from start)
    train_end_day: int = 135
    cal_end_day: int = 155
    test_end_day: int = 180
    cold_start_holdout_frac: float = 0.12  # 10-15% held-out items

    # General baseline (G) adaptive sample size K
    min_sample_k: int = 15
    store_window_days: int = 7
    area_window_days: int = 30
    national_window_days: int = 180
    prior_strength_alpha: float = 4.0  # Empirical Bayes pseudo-count

    # Stratified serving tiers (hours since last signal)
    head_max_hours: float = 10.0
    torso_max_hours: float = 24.0 * 30.0  # 30 days

    # Operational decision thresholds
    low_stock_badge_threshold: float = 0.60
    verify_threshold: float = 0.75
    low_confidence_threshold: float = 0.45

    # Monitoring contract thresholds
    max_brier_degradation_rel: float = 0.10  # 10% relative threshold
    max_tier_ece: float = 0.06
    max_rt_override_rate: float = 0.25
    min_narrative_faithfulness: float = 0.90

    def __post_init__(self) -> None:
        object.__setattr__(self, "artifacts_dir", self.project_root / "artifacts")
        object.__setattr__(self, "reports_dir", self.project_root / "reports")


CATEGORIES = {
    "Produce": {"base_avail": 0.78, "restock_median_h": 2.0, "restock_sigma": 0.55, "disruption_sens": 1.3},
    "Dairy & Eggs": {"base_avail": 0.84, "restock_median_h": 2.5, "restock_sigma": 0.50, "disruption_sens": 1.1},
    "Bakery": {"base_avail": 0.72, "restock_median_h": 3.5, "restock_sigma": 0.60, "disruption_sens": 1.0},
    "Meat & Seafood": {"base_avail": 0.75, "restock_median_h": 3.0, "restock_sigma": 0.55, "disruption_sens": 1.25},
    "Beverages": {"base_avail": 0.88, "restock_median_h": 4.0, "restock_sigma": 0.50, "disruption_sens": 0.9},
    "Pantry": {"base_avail": 0.91, "restock_median_h": 6.0, "restock_sigma": 0.65, "disruption_sens": 0.7},
    "Frozen": {"base_avail": 0.86, "restock_median_h": 4.5, "restock_sigma": 0.55, "disruption_sens": 0.85},
    "Snacks": {"base_avail": 0.89, "restock_median_h": 5.0, "restock_sigma": 0.55, "disruption_sens": 0.75},
}

TRENDING_FEATURE_COLS = [
    "p_G",
    "delta_found_12h",
    "delta_found_3d",
    "delta_found_7d",
    "delta_found_14d",
    "delta_found_30d",
    "category_shortage_idx",
    "area_oos_spike",
    "holiday_flag",
    "local_event_flag",
    "weather_severity",
    "store_traffic_norm",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

FEATURE_DISPLAY_NAMES = {
    "p_G": "General baseline found rate (p_G)",
    "delta_found_12h": "12-hour found-rate delta vs baseline",
    "delta_found_3d": "3-day found-rate delta vs baseline",
    "delta_found_7d": "7-day found-rate delta vs baseline",
    "delta_found_14d": "14-day found-rate delta vs baseline",
    "delta_found_30d": "30-day found-rate delta vs baseline",
    "category_shortage_idx": "Category supply-chain shortage index",
    "area_oos_spike": "Local area out-of-stock spike",
    "holiday_flag": "Holiday demand surge flag",
    "local_event_flag": "Local event / sports flag",
    "weather_severity": "Weather disruption severity",
    "store_traffic_norm": "Store shopper traffic index",
    "hour_sin": "Time-of-day (sin)",
    "hour_cos": "Time-of-day (cos)",
    "dow_sin": "Day-of-week (sin)",
    "dow_cos": "Day-of-week (cos)",
}
