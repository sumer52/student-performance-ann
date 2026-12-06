"""Prediction service shared by the API, the Streamlit app, batch jobs and CLI."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .bundle import BundleError, active_pointer, load_bundle, verify_bundle
from .evaluation import entropy
from .schema import (BY_NAME, FEATURE_NAMES, LABELS, SCHEMA_VERSION, coerce_features,
                     validate_feature_mapping)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = REPO_ROOT / "models"
LEGACY_FILES = ("student_performance.keras", "scaler.joblib", "metadata.json")


class ServiceUnavailable(RuntimeError):
    """Raised when no validated model can be served."""


class PredictionService:
    """One loaded model, one contract.

    The active bundle is verified on load. A legacy artifact is used only when no
    bundle exists, and every response then says so.
    """

    def __init__(self, models_root: Path | None = None, allow_legacy: bool = True):
        self.models_root = Path(models_root or MODELS_ROOT)
        self.allow_legacy = allow_legacy
        self._lock = threading.Lock()
        self._model = None
        self._metadata: dict | None = None
        self._mode = "unloaded"
        self._reason = "model not loaded"
        self._explain_cache: dict[str, Any] = {}
        self.reload()

    # -- lifecycle --------------------------------------------------------
    def reload(self) -> dict:
        with self._lock:
            self._model = None
            self._metadata = None
            self._explain_cache = {}
            pointer = active_pointer(self.models_root)
            if pointer:
                directory = self.models_root / pointer["path"]
                try:
                    model, manifest = load_bundle(directory)
                except BundleError as exc:
                    self._mode, self._reason = "error", str(exc)
                    return self.status()
                self._model, self._metadata, self._mode = model, manifest, "bundle"
                self._reason = f"active bundle {manifest['model_version']} verified"
                return self.status()
            if self.allow_legacy:
                legacy = self._load_legacy()
                if legacy:
                    self._model, self._metadata, self._mode = legacy, legacy["manifest"], "legacy"
                    self._reason = "no v2 bundle found; serving the legacy ANN artifact (uncalibrated)"
                    return self.status()
            self._mode = "missing"
            self._reason = "no active model bundle; run `python -m student_performance.cli benchmark`"
            return self.status()

    def _load_legacy(self):
        if not all((self.models_root / name).exists() for name in LEGACY_FILES):
            return None
        try:
            metadata = json.loads((self.models_root / "metadata.json").read_text(encoding="utf-8"))
            if metadata.get("labels") != LABELS or metadata.get("features") != FEATURE_NAMES:
                return None
            from .legacy import LegacyAnnModel

            model = LegacyAnnModel(self.models_root)
            return {"model": model, "manifest": model.manifest}
        except Exception as exc:  # corrupt legacy artifact must not crash import
            self._reason = f"legacy artifact unusable: {exc}"
            return None

    @property
    def model(self):
        if self._model is None:
            raise ServiceUnavailable(self._reason)
        return self._model if self._mode != "legacy" else self._model["model"]

    def status(self) -> dict:
        manifest = self._metadata if self._mode in {"bundle", "legacy"} else None
        return {
            "ready": self._mode in {"bundle", "legacy"},
            "mode": self._mode,
            "reason": self._reason,
            "model_version": (manifest or {}).get("model_version"),
            "calibrated": (manifest or {}).get("calibration", {}).get("method") not in (None, "identity")
            if self._mode == "bundle" else False,
            "calibration_method": (manifest or {}).get("calibration", {}).get("method") or "none",
            "schema_version": SCHEMA_VERSION,
            "classes": LABELS,
        }

    # -- inference --------------------------------------------------------
    def _ood_flags(self, values: dict[str, float]) -> list[str]:
        if self._mode != "bundle":
            return [name for name, value in values.items() if value < BY_NAME[name].minimum or value > BY_NAME[name].maximum]
        bounds = (self._metadata or {}).get("files") and None
        reference = getattr(self, "_reference", None)
        if reference is None:
            path = self.models_root / (active_pointer(self.models_root) or {}).get("path", "") / "reference_profile.json"
            reference = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"features": {}}
            self._reference = reference
        flagged = []
        for name, value in values.items():
            stats = reference.get("features", {}).get(name)
            if not stats:
                continue
            if stats.get("std") and stats["std"] > 0:
                zscore = (value - stats["mean"]) / stats["std"]
                if abs(zscore) > 3.0:
                    flagged.append(name)
            elif value < stats.get("min", value) or value > stats.get("max", value):
                flagged.append(name)
        del bounds
        return flagged

    def predict(self, raw: dict, *, threshold: float | None = None) -> dict:
        issues = validate_feature_mapping(raw)
        if issues:
            raise ValueError("; ".join(issue.message for issue in issues))
        values = coerce_features(raw)
        frame = pd.DataFrame([values], columns=FEATURE_NAMES)
        probabilities = np.asarray(self.model.predict_proba(frame), dtype=float)[0]
        if not np.isfinite(probabilities).all() or probabilities.sum() <= 0:
            raise ServiceUnavailable("model produced invalid probabilities")
        probabilities = probabilities / probabilities.sum()
        index = int(probabilities.argmax())
        threshold = 0.45 if threshold is None else float(threshold)
        status = self.status()
        uncertainty_flags = self._ood_flags(values)
        return {
            "predicted_category": LABELS[index],
            "confidence": float(probabilities[index]),
            "probabilities": {label: float(probabilities[i]) for i, label in enumerate(LABELS)},
            "confidence_note": ("Calibrated probability, still not a guarantee of an individual student outcome."
                                if status["calibrated"] else
                                "Uncalibrated model score; not a probability of an individual student outcome."),
            "calibrated": status["calibrated"],
            "calibration_method": status["calibration_method"],
            "out_of_dataset_range_features": uncertainty_flags,
            "uncertainty": {
                "max_probability": float(probabilities[index]),
                "entropy": float(entropy(probabilities[None, :])[0]),
                "entropy_normalised": float(entropy(probabilities[None, :])[0] / np.log(len(LABELS))),
                "abstained": bool(probabilities[index] < threshold),
                "abstain_threshold": threshold,
                "flags": ("outside_training_range" if uncertainty_flags else None),
                "method": "max calibrated probability + predictive entropy; out-of-range features flagged by z-score",
                "not_a_guarantee": True,
            },
            "model_version": status["model_version"],
            "schema_version": SCHEMA_VERSION,
            "explanation_available": bool(self._mode in {"bundle", "legacy"}),
        }

    def predict_many(self, rows: Iterable[dict]) -> list[dict]:
        return [self.predict(row) for row in rows]

    # -- explanations -----------------------------------------------------
    def explain(self, raw: dict, target_class: str | None = None) -> dict:
        prediction = self.predict(raw)
        if target_class is not None and target_class not in LABELS:
            raise ValueError(f"target_class must be one of {LABELS}")
        try:
            from .explain import background_sample, local_explanation, shap_explanations

            frame = pd.DataFrame([coerce_features(raw)], columns=FEATURE_NAMES)
            background = self._explanation_background()
            values = shap_explanations(self.model, frame, background, max_rows=1, seed=42)
            values["model_version"] = prediction["model_version"]
            local = local_explanation(self.model, values, 0,
                                      LABELS.index(target_class) if target_class else None,
                                      top_k=5)
            local["prediction"] = prediction
            return local
        except Exception as exc:  # explanation failure must never break prediction
            return {
                "status": "explanation_unavailable",
                "reason": f"explainer could not run: {type(exc).__name__}",
                "prediction": prediction,
                "caveat": "The prediction above is still valid; no explanation is invented.",
            }

    def _explanation_background(self) -> pd.DataFrame:
        cached = getattr(self, "_background", None)
        if cached is not None:
            return cached
        data_path = REPO_ROOT / "data" / "student_data.csv"
        frame = pd.read_csv(data_path, usecols=FEATURE_NAMES).dropna().sample(
            n=100, random_state=42) if data_path.exists() else pd.DataFrame(columns=FEATURE_NAMES)
        if frame.empty:
            frame = pd.DataFrame([{name: (BY_NAME[name].minimum + BY_NAME[name].maximum) / 2
                                   for name in FEATURE_NAMES}])
        self._background = frame
        return frame

    def schema(self) -> dict:
        from .schema import schema_payload

        bounds = None
        if self._mode == "legacy":
            metadata = json.loads((self.models_root / "metadata.json").read_text(encoding="utf-8"))
            bounds = metadata.get("feature_bounds")
        return schema_payload(bounds)


_service: PredictionService | None = None
_service_lock = threading.Lock()


def get_service() -> PredictionService:
    global _service
    with _service_lock:
        if _service is None:
            _service = PredictionService()
    return _service


def verify_model_dir(path: Path) -> dict:
    return verify_bundle(path)
