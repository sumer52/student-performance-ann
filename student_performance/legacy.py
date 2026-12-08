"""Adapter for the historical (legacy) ANN artifact kept at models/."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .schema import FEATURE_NAMES, LABELS


class LegacyAnnModel:
    """The original 2025-era bundle: scaler.joblib + student_performance.keras.

    Wrapped so the shared service contract works unchanged. Its scores are
    uncalibrated and it was trained on the historical 70/15/15 split, so any score
    measured on the new evaluation partition is not an independent estimate.
    """

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        metadata = json.loads((self.model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.scaler = joblib.load(self.model_dir / "scaler.joblib")
        import tensorflow as tf

        self.model = tf.keras.models.load_model(self.model_dir / "student_performance.keras", compile=False)
        self.classes_ = LABELS
        self.manifest = {
            "model_version": "legacy-1.0.0",
            "family": "ann",
            "calibration": {"method": "none"},
            "features": metadata.get("features", FEATURE_NAMES),
            "class_order": metadata.get("labels", LABELS),
            "dataset_sha256": metadata.get("dataset_sha256"),
            "split": "historical 70/15/15 row split (seed 42)",
            "note": "Pre-existing artifact; not retrained by the v2 pipeline.",
        }

    def predict_proba(self, X) -> np.ndarray:
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X), columns=FEATURE_NAMES)
        scaled = self.scaler.transform(frame[FEATURE_NAMES].astype(float)).astype("float32")
        probabilities = self.model.predict(scaled, verbose=0)
        return np.asarray(probabilities, dtype=float)

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
