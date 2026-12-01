"""Probability calibration (Isotonic Regression & Platt Scaling) on held-out slice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


@dataclass
class CalibrationComparison:
    """Comparison of uncalibrated, Platt, and Isotonic calibration on cal slice."""

    raw_brier: float
    platt_brier: float
    isotonic_brier: float
    selected_method: str


class ProbabilityCalibrator:
    """Fits both Platt scaling and Isotonic regression and selects the better Brier score."""

    def __init__(self, method: str = "auto") -> None:
        self.method = method
        self.isotonic = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        self.platt = LogisticRegression(C=1.0, solver="lbfgs")
        self.active_method: str = "isotonic"
        self.comparison: CalibrationComparison | None = None

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    def fit(self, p_raw: np.ndarray, y_true: np.ndarray) -> "ProbabilityCalibrator":
        """Fit Platt & Isotonic on a held-out temporal calibration slice."""
        self.isotonic.fit(p_raw, y_true)
        self.platt.fit(self._to_logit(p_raw), y_true)

        p_iso = self.isotonic.predict(p_raw)
        p_platt = self.platt.predict_proba(self._to_logit(p_raw))[:, 1]

        raw_brier = float(brier_score_loss(y_true, p_raw))
        platt_brier = float(brier_score_loss(y_true, p_platt))
        iso_brier = float(brier_score_loss(y_true, p_iso))

        if self.method in ("isotonic", "platt"):
            self.active_method = self.method
        else:
            self.active_method = "isotonic" if iso_brier <= platt_brier else "platt"

        self.comparison = CalibrationComparison(
            raw_brier=raw_brier,
            platt_brier=platt_brier,
            isotonic_brier=iso_brier,
            selected_method=self.active_method,
        )
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        """Apply selected calibrator to raw probabilities."""
        if self.active_method == "isotonic":
            return np.clip(self.isotonic.predict(p_raw), 0.01, 0.99)
        return np.clip(self.platt.predict_proba(self._to_logit(p_raw))[:, 1], 0.01, 0.99)

    def transform_all(self, p_raw: np.ndarray) -> Dict[str, np.ndarray]:
        """Return both isotonic and platt calibrated probabilities."""
        return {
            "isotonic": np.clip(self.isotonic.predict(p_raw), 0.01, 0.99),
            "platt": np.clip(self.platt.predict_proba(self._to_logit(p_raw))[:, 1], 0.01, 0.99),
        }
