"""Probability calibration fitted on a partition the base model never saw.

Method choice happens on development folds; only the chosen method is fitted on
the reserved calibration partition, and the base model is never refitted after
that without rebuilding the calibrator.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar

from .evaluation import classification_metrics, probabilities_valid, reliability_table
from .models import NeuralPipeline
from .schema import LABELS


class IdentityCalibrator:
    method = "identity"

    def transform(self, proba: np.ndarray) -> np.ndarray:
        return np.asarray(proba, dtype=float)

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "IdentityCalibrator":
        self.fitted_on_rows = int(len(y))
        return self

    def state(self) -> dict:
        return {"method": self.method, "temperature": 1.0}


class TemperatureCalibrator:
    """p' = softmax(log(p) / T); exact temperature scaling for softmax outputs."""

    method = "temperature"

    def __init__(self, bounds: tuple[float, float] = (0.25, 10.0)):
        self.bounds = bounds
        self.temperature = 1.0
        self.nll_before = None
        self.nll_after = None

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "TemperatureCalibrator":
        logits = _safe_log(proba)

        def objective(temperature: float) -> float:
            return _nll(_softmax(logits / temperature), y)

        before = objective(1.0)
        solution = minimize_scalar(objective, bounds=self.bounds, method="bounded")
        best = float(solution.x) if solution.success else 1.0
        after = objective(best)
        if not np.isfinite(after) or after > before + 1e-9:
            best, after = 1.0, before
        self.temperature = round(best, 6)
        self.nll_before = float(before)
        self.nll_after = float(after)
        self.fitted_on_rows = int(len(y))
        return self

    def transform(self, proba: np.ndarray) -> np.ndarray:
        return _softmax(_safe_log(proba) / self.temperature)

    def state(self) -> dict:
        return {"method": self.method, "temperature": self.temperature,
                "nll_before": self.nll_before, "nll_after": self.nll_after,
                "fitted_on_rows": getattr(self, "fitted_on_rows", None)}


def _safe_log(proba: np.ndarray) -> np.ndarray:
    return np.log(np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(axis=1, keepdims=True)


def _nll(proba: np.ndarray, y: np.ndarray) -> float:
    picked = np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(picked)))


def build_calibrator(method: str):
    if method == "identity":
        return IdentityCalibrator()
    if method == "temperature":
        return TemperatureCalibrator()
    raise ValueError(f"unsupported calibration method: {method}")


def choose_calibration_method(dev_probabilities: list[tuple[np.ndarray, np.ndarray]],
                              methods: list[str]) -> dict:
    """Compare methods on development folds only; lower log loss wins, identity on ties."""
    results = []
    for method in methods:
        scores = []
        for proba, y in dev_probabilities:
            calibrator = build_calibrator(method).fit(proba, y)
            scores.append(_nll(calibrator.transform(proba), y))
        results.append({"method": method, "mean_dev_log_loss": float(np.mean(scores)),
                        "folds": [float(score) for score in scores]})
    winner = min(results, key=lambda item: (item["mean_dev_log_loss"], item["method"] != "identity"))
    return {"candidates": results, "selected": winner["method"],
            "rule": "lowest mean development-fold log loss; identity preferred on a tie",
            "note": "candidate comparison used development folds only"}


class CalibratedModel:
    """One bundle: fitted base model + the calibrator that belongs to it."""

    def __init__(self, base_model: Any, calibrator: Any, *, family: str, feature_names: list[str],
                 engineered: bool = True):
        self.base_model = base_model
        self.calibrator = calibrator
        self.family = family
        self.feature_names = feature_names
        self.engineered = engineered

    def predict_proba_raw(self, X: Any) -> np.ndarray:
        return np.asarray(self.base_model.predict_proba(X), dtype=float)

    def predict_proba(self, X: Any) -> np.ndarray:
        proba = self.calibrator.transform(self.predict_proba_raw(X))
        if not probabilities_valid(proba):
            raise AssertionError("calibrated probabilities are invalid")
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    @property
    def classes_(self) -> list[str]:
        return LABELS

    def save(self, directory: Path, stem: str = "model") -> dict:
        from .models import save_model

        directory.mkdir(parents=True, exist_ok=True)
        base_info = save_model(self.base_model, directory, f"{stem}_base")
        calibrator_path = directory / f"{stem}_calibrator.joblib"
        joblib.dump({"calibrator": self.calibrator, "family": self.family,
                     "feature_names": self.feature_names, "engineered": self.engineered}, calibrator_path)
        return {
            "base": base_info,
            "base_kind": "ann_pipeline" if isinstance(self.base_model, NeuralPipeline) else "sklearn_pipeline",
            "calibrator_file": calibrator_path.name,
            "calibrator_bytes": calibrator_path.stat().st_size,
            "calibrator": self.calibrator.state(),
        }

    @classmethod
    def load(cls, directory: Path, stem: str = "model", kind: str = "sklearn_pipeline") -> "CalibratedModel":
        from .models import load_model

        payload = joblib.load(directory / f"{stem}_calibrator.joblib")
        base = load_model(directory, f"{stem}_base", kind)
        return cls(base, payload["calibrator"], family=payload["family"],
                   feature_names=payload["feature_names"], engineered=payload["engineered"])


def calibration_report(pre: np.ndarray, post: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Pre/post log loss, multiclass Brier, reliability tables and ECE."""
    pre_metrics = classification_metrics(y, pre.argmax(axis=1), pre)
    post_metrics = classification_metrics(y, post.argmax(axis=1), post)
    return {
        "before": {"log_loss": pre_metrics["log_loss"], "multiclass_brier": pre_metrics["multiclass_brier"],
                   "ece": pre_metrics["ece"], "reliability": reliability_table(y, pre, bins),
                   "accuracy": pre_metrics["accuracy"]},
        "after": {"log_loss": post_metrics["log_loss"], "multiclass_brier": post_metrics["multiclass_brier"],
                  "ece": post_metrics["ece"], "reliability": reliability_table(y, post, bins),
                  "accuracy": post_metrics["accuracy"]},
        "bins": bins,
        "ece_definition": "sum over bins of (bin share) * |accuracy - mean confidence|",
        "note": "ECE alone is not proof of reliability; see the reliability table and sample counts.",
    }
