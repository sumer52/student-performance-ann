"""Backward-compatible inference entry point.

The historical ANN bundle at models/ is still loadable, but the shared service
prefers a verified v2 release bundle when one is active. `predict_features`
keeps its original return contract and adds provenance fields.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

with (MODEL_DIR / "metadata.json").open(encoding="utf-8") as _handle:
    METADATA = json.load(_handle)

FEATURES = METADATA["features"]
LABELS = METADATA["labels"]

from student_performance.service import get_service  # noqa: E402  (needs FEATURES first)


def predict_features(features: dict) -> dict:
    """Predict one student's category using the active verified model.

    Returns the historical keys (predicted_category, confidence, probabilities,
    out_of_dataset_range_features, confidence_note) plus model_version,
    calibrated and uncertainty. Impossible values are rejected; values outside
    the training range are accepted and flagged.
    """
    result = get_service().predict(features)
    return {
        "predicted_category": result["predicted_category"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "out_of_dataset_range_features": result["out_of_dataset_range_features"],
        "confidence_note": result["confidence_note"],
        "calibrated": result["calibrated"],
        "model_version": result["model_version"],
        "uncertainty": result["uncertainty"],
    }
