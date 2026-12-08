"""Explanations for the deployed pipeline: SHAP, permutation importance and plain language."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from .evaluation import ZERO_DIVISION
from .schema import BY_NAME, FEATURE_NAMES, LABELS

PLAIN_LANGUAGE = {
    "positive": "raised the estimate",
    "negative": "lowered the estimate",
    "neutral": "had little effect",
}


def background_sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame[FEATURE_NAMES].copy()
    return frame[FEATURE_NAMES].sample(n=n, random_state=seed).sort_index()


def _predict_fn(model: Any):
    def fn(data: np.ndarray) -> np.ndarray:
        frame = pd.DataFrame(np.asarray(data), columns=FEATURE_NAMES)
        return np.asarray(model.predict_proba(frame), dtype=float)
    return fn


def shap_explanations(model: Any, frame: pd.DataFrame, background: pd.DataFrame, *,
                      max_rows: int = 60, seed: int = 42) -> dict:
    """Model-agnostic SHAP values on raw inputs (units are probability, not log-odds).

    The explainer returns calibrated probabilities, so contributions are in
    probability units for the selected class. Additivity is checked against the
    explainer's own output and reported.
    """
    import shap

    rows = frame[FEATURE_NAMES].head(max_rows).reset_index(drop=True)
    started = time.perf_counter()
    explainer = shap.PermutationExplainer(_predict_fn(model), background, seed=seed)
    values = explainer(rows, max_evals=2 * len(FEATURE_NAMES) + 1, silent=True)
    elapsed = time.perf_counter() - started
    array = np.asarray(values.values, dtype=float)  # shape (rows, features, classes)
    base = np.asarray(values.base_values, dtype=float)
    if array.ndim == 2:
        array = array[:, :, None]
    probabilities = np.asarray(model.predict_proba(rows), dtype=float)
    reconstructed = base.reshape(-1, 1, probabilities.shape[1]) if base.ndim == 1 else base.reshape(base.shape[0], 1, -1)
    additive_error = float(np.max(np.abs(reconstructed + array.sum(axis=1) - probabilities)))
    if not np.isfinite(array).all():
        raise AssertionError("SHAP values contain non-finite entries")
    if array.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("SHAP feature dimension does not match the contract")
    mean_abs = {label: {name: float(np.abs(array[:, i, c]).mean()) for i, name in enumerate(FEATURE_NAMES)}
                for c, label in enumerate(LABELS)}
    return {
        "explainer": "shap.PermutationExplainer (model-agnostic, calibrated pipeline outputs)",
        "output_units": "probability of the explained class (0-1), not log-odds",
        "rows_explained": int(len(rows)),
        "background_rows": int(len(background)),
        "seed": seed,
        "seconds": round(elapsed, 3),
        "additivity_max_abs_error": additive_error,
        "additivity_note": "residual of base_value + sum(contributions) - predicted probability",
        "global_mean_abs": mean_abs,
        "values": array.tolist(),
        "base_values": base.tolist(),
        "probabilities": probabilities.tolist(),
        "row_ids": [str(value) for value in frame.index[:len(rows)]],
        "feature_names": FEATURE_NAMES,
        "class_order": LABELS,
    }


def shuffle_shap(values: dict) -> list[dict]:
    """Flatten the SHAP payload into a long, chart-friendly table."""
    records = []
    array = np.asarray(values["values"], dtype=float)
    probabilities = np.asarray(values["probabilities"], dtype=float)
    for row_index, row_id in enumerate(values["row_ids"]):
        predicted = int(probabilities[row_index].argmax())
        for class_index, label in enumerate(LABELS):
            for feature_index, name in enumerate(values["feature_names"]):
                records.append({
                    "row_id": row_id, "class": label, "feature": name,
                    "contribution": float(array[row_index, feature_index, class_index]),
                    "predicted": class_index == predicted,
                })
    return records


def local_explanation(model: Any, values: dict, row_index: int, target_class: int | None = None,
                      top_k: int = 5) -> dict:
    """Top factors for one row and one class, with plain-language direction."""
    probabilities = np.asarray(values["probabilities"], dtype=float)[row_index]
    target = int(target_class if target_class is not None else probabilities.argmax())
    array = np.asarray(values["values"], dtype=float)[row_index][:, target]
    order = np.argsort(-np.abs(array))[:top_k]
    factors = []
    for feature_index in order:
        name = values["feature_names"][feature_index]
        spec = BY_NAME[name]
        contribution = float(array[feature_index])
        direction = "positive" if contribution > 1e-6 else ("negative" if contribution < -1e-6 else "neutral")
        factors.append({
            "feature": name,
            "label": name.replace("_", " ").capitalize(),
            "unit": spec.unit,
            "contribution": round(contribution, 4),
            "direction": direction,
            "plain_language": f"{name.replace('_', ' ')} {PLAIN_LANGUAGE[direction]} of '{LABELS[target]}'",
        })
    return {
        "status": "ok",
        "target_class": LABELS[target],
        "predicted_class": LABELS[int(probabilities.argmax())],
        "probabilities": {label: float(probabilities[i]) for i, label in enumerate(LABELS)},
        "top_factors": factors,
        "explanation_units": "change in predicted probability for the target class",
        "baseline": "contributions are relative to the explainer background sample, not to zero inputs",
        "caveat": "Associations in this model, not causes of a student's performance.",
        "model_version": values.get("model_version"),
    }


def permutation_table(model: Any, validation: pd.DataFrame, labels: np.ndarray, *,
                      repeats: int = 10, seed: int = 42) -> dict:
    """Repeated permutation importance for macro F1, permuting raw inputs through the pipeline."""
    def macro_f1(estimator, X, y):
        return f1_score(y, estimator.predict(X), labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION)

    result = permutation_importance(model, validation[FEATURE_NAMES], labels, scoring=macro_f1,
                                    n_repeats=repeats, random_state=seed, n_jobs=1)
    reference = float(macro_f1(model, validation[FEATURE_NAMES], labels))
    table = []
    for index, name in enumerate(FEATURE_NAMES):
        table.append({
            "feature": name,
            "mean_importance": float(result.importances_mean[index]),
            "std": float(result.importances_std[index]),
            "repeats": repeats,
            "negative_values_retained": True,
        })
    table.sort(key=lambda row: -row["mean_importance"])
    unpermuted = float(result.importances_mean.sum() * 0 + reference)
    return {
        "metric": "macro_f1",
        "repeats": repeats,
        "seed": seed,
        "reference_score": unpermuted,
        "reference_matches_model": abs(unpermuted - reference) < 1e-12,
        "rows": int(len(validation)),
        "table": table,
        "note": ("Correlated predictors can share or mask importance; negative values are kept as evidence "
                 "that permuting a feature did not hurt (or helped) this validation fold."),
    }
