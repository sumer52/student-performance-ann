"""Feature engineering kept inside the serialised pipeline.

Only information available at prediction time is used. Formulas avoid arbitrary
composite scores that would reconstruct the supplied label.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .schema import FEATURE_NAMES, TARGET


ENGINEERED_SPECS: list[dict[str, str]] = [
    {
        "name": "study_attendance_interaction",
        "formula": "min(study_hours_per_week, 40) / 40 * attendance_pct / 100",
        "rationale": "Study time only helps if classes are attended; a bounded interaction of the two engagement measures.",
        "availability": "both inputs are known before the reporting period ends",
        "unit": "index 0-1",
    },
    {
        "name": "preparation_consistency",
        "formula": "assignment_completion_pct / 100 * previous_score / 100",
        "rationale": "Sustained assignment completion applied to prior attainment; a proxy for steady preparation.",
        "availability": "prior-period score and current completion are available at prediction time",
        "unit": "index 0-1",
    },
    {
        "name": "rest_deficit",
        "formula": "(7.5 - sleep_hours_per_day) / 7.5  (clipped to -1..1)",
        "rationale": "Deviation from a commonly cited 7.5-hour sleep midpoint; handles the zero denominator explicitly.",
        "availability": "self-reported at prediction time",
        "unit": "index -1..1",
    },
]

ENGINEERED_NAMES = [spec["name"] for spec in ENGINEERED_SPECS]


def engineer_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Vectorised engineered features with explicit zero-denominator handling."""
    if set(FEATURE_NAMES) - set(frame.columns):
        missing = sorted(set(FEATURE_NAMES) - set(frame.columns))
        raise ValueError(f"cannot engineer features; missing {missing}")
    output = pd.DataFrame(index=frame.index)
    for name in FEATURE_NAMES:
        output[name] = frame[name].astype(float)
    study = output["study_hours_per_week"].clip(lower=0, upper=40) / 40.0
    output["study_attendance_interaction"] = study * output["attendance_pct"].clip(lower=0, upper=100) / 100.0
    output["preparation_consistency"] = (
        output["assignment_completion_pct"].clip(lower=0, upper=100) / 100.0
        * output["previous_score"].clip(lower=0, upper=100) / 100.0
    )
    output["rest_deficit"] = ((7.5 - output["sleep_hours_per_day"].clip(lower=0, upper=24)) / 7.5).clip(-1, 1)
    if TARGET in frame.columns:
        # Kept for splitting/audits only; never part of the model matrix.
        output[TARGET] = frame[TARGET]
    return output


class EngineeredFeatures(BaseEstimator, TransformerMixin):
    """Pipeline step that turns the raw contract into the model matrix.

    Parameters stay learned-free (deterministic formulas), so there is no fitted
    state that could leak from a holdout partition. Column order is fixed and
    exported with the bundle.
    """

    def __init__(self, engineered: bool = True):
        self.engineered = engineered

    def fit(self, X: Any, y: Any = None) -> "EngineeredFeatures":
        self.feature_names_in_ = list(getattr(X, "columns", []))
        return self

    def transform(self, X: Any) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURE_NAMES)
        columns = feature_list(self.engineered)
        engineered = engineer_frame(frame) if self.engineered else frame.copy()
        matrix = engineered[columns]
        self.feature_names_out_ = list(columns)
        return matrix.to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names = list(getattr(self, "feature_names_out_", []))
        if not names:
            names = FEATURE_NAMES + (ENGINEERED_NAMES if self.engineered else [])
        return np.asarray(names, dtype=object)


def feature_list(engineered: bool) -> list[str]:
    return FEATURE_NAMES + (ENGINEERED_NAMES if engineered else [])
