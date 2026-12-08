"""Metrics, confusion matrices, probability quality and recomputation checks."""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)

from .schema import LABELS

ZERO_DIVISION = 0  # explicit policy: undefined precision/recall are reported as 0.0


def probabilities_valid(proba: np.ndarray, tolerance: float = 1e-6) -> bool:
    array = np.asarray(proba, dtype=float)
    if array.ndim != 2 or array.shape[1] != len(LABELS):
        return False
    if not np.isfinite(array).all():
        return False
    if (array < -tolerance).any():
        return False
    return bool(np.allclose(array.sum(axis=1), 1.0, atol=1e-5))


def classification_metrics(y_true: Iterable, y_pred: Iterable, proba: np.ndarray | None = None) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=ZERO_DIVISION)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION)
    payload = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": {
            label: {
                "precision": float(precision[index]), "recall": float(recall[index]),
                "f1": float(f1[index]), "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "class_order": LABELS,
        "zero_division_policy": "undefined precision/recall reported as 0.0",
    }
    if proba is not None:
        array = np.asarray(proba, dtype=float)
        if not probabilities_valid(array):
            raise ValueError("probability matrix is invalid (shape, finiteness or normalisation)")
        # float32 model outputs can drift by ~1e-7; renormalise before log loss and Brier.
        array = array / array.sum(axis=1, keepdims=True)
        payload["log_loss"] = float(log_loss(y_true, array, labels=[0, 1, 2]))
        payload["multiclass_brier"] = float(np.mean(np.sum(
            (array - np.eye(len(LABELS))[y_true]) ** 2, axis=1)))
        payload["ece"] = expected_calibration_error(y_true, array)
        payload["mean_confidence"] = float(array.max(axis=1).mean())
    return payload


def confusion_payload(y_true: Iterable, y_pred: Iterable, title: str = "", partition: str = "") -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals > 0)
    if int(matrix.sum()) != len(y_true):
        raise AssertionError("confusion matrix does not account for every evaluated row")
    return {
        "labels": LABELS,
        "raw": matrix.astype(int).tolist(),
        "row_normalized": np.round(normalized, 4).tolist(),
        "support": [int(value) for value in matrix.sum(axis=1)],
        "total": int(matrix.sum()),
        "title": title,
        "partition": partition,
        "normalisation_note": "row-normalised cells are recall per true class",
    }


def expected_calibration_error(y_true: Iterable, proba: np.ndarray, bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    confidence = proba.max(axis=1)
    predicted = proba.argmax(axis=1)
    correct = (predicted == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    error = 0.0
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (confidence > low) & (confidence <= high) if index > 0 else (confidence >= low) & (confidence <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        gap = abs(correct[mask].mean() - confidence[mask].mean())
        error += count / total * gap
    return float(error)


def reliability_table(y_true: Iterable, proba: np.ndarray, bins: int = 10) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    confidence = np.asarray(proba, dtype=float).max(axis=1)
    predicted = np.asarray(proba).argmax(axis=1)
    correct = predicted == y_true
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        low, high = float(edges[index]), float(edges[index + 1])
        mask = (confidence > low) & (confidence <= high) if index > 0 else (confidence >= low) & (confidence <= high)
        count = int(mask.sum())
        rows.append({
            "bin": f"{low:.1f}-{high:.1f}", "count": count,
            "mean_confidence": float(confidence[mask].mean()) if count else None,
            "accuracy": float(correct[mask].mean()) if count else None,
        })
    return {"bins": bins, "rows": rows, "ece": expected_calibration_error(y_true, proba, bins)}


def bootstrap_ci(y_true: Iterable, y_pred: Iterable, metric: str = "macro_f1",
                 n_boot: int = 1000, seed: int = 42, unit: str = "student row") -> dict:
    """Percentile bootstrap over independent student rows (the resampling unit)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if metric == "accuracy":
            values.append(float((y_true[idx] == y_pred[idx]).mean()))
        else:
            values.append(float(f1_score(y_true[idx], y_pred[idx], labels=[0, 1, 2],
                                         average="macro", zero_division=ZERO_DIVISION)))
    array = np.asarray(values)
    point = (float((y_true == y_pred).mean()) if metric == "accuracy"
             else float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION)))
    return {
        "metric": metric, "point": point, "n_boot": n_boot, "seed": seed,
        "lower": float(np.percentile(array, 2.5)), "upper": float(np.percentile(array, 97.5)),
        "unit": unit,
        "assumption": ("rows are treated as independent samples; folds are not independent and are "
                       "never used as bootstrap units"),
    }


def recompute_from_predictions(predictions: pd.DataFrame) -> dict:
    """Gate B: rebuild headline metrics from the stored out-of-fold prediction table."""
    required = {"y_true", "y_pred", "prob_low", "prob_medium", "prob_high"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction table missing columns: {sorted(missing)}")
    proba = predictions[["prob_low", "prob_medium", "prob_high"]].to_numpy(dtype=float)
    metrics = classification_metrics(predictions["y_true"], predictions["y_pred"], proba)
    metrics["recomputed_rows"] = int(len(predictions))
    metrics["row_ids_unique"] = bool(predictions["row_id"].is_unique) if "row_id" in predictions else None
    return metrics


def paired_bootstrap_difference(y_true: Iterable, pred_a: Iterable, pred_b: Iterable,
                                n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired row bootstrap of macro-F1 difference (A minus B)."""
    y_true = np.asarray(y_true, dtype=int)
    a = np.asarray(pred_a, dtype=int)
    b = np.asarray(pred_b, dtype=int)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            differences.append(0.0)
            continue
        score_a = f1_score(y_true[idx], a[idx], labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION)
        score_b = f1_score(y_true[idx], b[idx], labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION)
        differences.append(float(score_a - score_b))
    array = np.asarray(differences)
    observed = float(f1_score(y_true, a, labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION)
                     - f1_score(y_true, b, labels=[0, 1, 2], average="macro", zero_division=ZERO_DIVISION))
    return {
        "difference_point": observed,
        "lower": float(np.percentile(array, 2.5)), "upper": float(np.percentile(array, 97.5)),
        "n_boot": n_boot, "seed": seed, "unit": "student row",
        "crosses_zero": bool(np.percentile(array, 2.5) <= 0 <= np.percentile(array, 97.5)),
        "interpretation": "a 95% interval crossing zero means the difference is inconclusive at this sample size",
    }


def entropy(proba: np.ndarray) -> np.ndarray:
    array = np.clip(np.asarray(proba, dtype=float), 1e-12, 1.0)
    return -np.sum(array * np.log(array), axis=1)


def mean_std(values: Iterable[float]) -> dict:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()), "max": float(array.max()), "n": int(array.size),
        "dispersion_note": "standard deviation is not a confidence interval",
    }


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
