"""Cross-validation, shared folds and out-of-fold prediction evidence."""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from .evaluation import classification_metrics, confusion_payload, mean_std
from .models import build_model, encode_labels
from .schema import LABELS, TARGET


def out_of_fold_evidence(train_frame: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]],
                         build: Callable[[int], Any], *, family: str, seed: int,
                         fold_offset: int = 0) -> dict:
    """Fit one fresh pipeline per fold and collect out-of-fold predictions.

    `train_frame` must be the development partition only. The builder receives the
    fold seed so repeated-seed studies differ only in training randomness.
    """
    labels = encode_labels(train_frame[TARGET])
    rows = []
    fold_scores = []
    histories = []
    started = time.perf_counter()
    for fold_id, (train_idx, valid_idx) in enumerate(folds):
        model = build(seed + fold_id)
        fit_started = time.perf_counter()
        model.fit(train_frame.iloc[train_idx], labels[train_idx])
        fit_seconds = time.perf_counter() - fit_started
        proba = np.asarray(model.predict_proba(train_frame.iloc[valid_idx]), dtype=float)
        predicted = proba.argmax(axis=1)
        score = classification_metrics(labels[valid_idx], predicted, proba)
        score["fold"] = fold_id + fold_offset
        score["fit_seconds"] = fit_seconds
        score["train_rows"] = int(len(train_idx))
        score["valid_rows"] = int(len(valid_idx))
        fold_scores.append(score)
        if hasattr(model, "history_"):
            histories.append({"fold": fold_id + fold_offset, "history": model.history_,
                              "best_epoch": model.best_epoch_, "epochs_trained": model.epochs_trained_,
                              "stopping_reason": model.stopping_reason_})
        frame = pd.DataFrame({
            "row_id": [f"dev-{index}" for index in valid_idx],
            "dev_index": valid_idx,
            "fold": fold_id + fold_offset,
            "y_true": labels[valid_idx],
            "y_pred": predicted,
            "prob_low": proba[:, 0],
            "prob_medium": proba[:, 1],
            "prob_high": proba[:, 2],
            "confidence": proba.max(axis=1),
            "model_id": family,
            "seed": seed,
        })
        rows.append(frame)
    predictions = pd.concat(rows, ignore_index=True)
    total_seconds = time.perf_counter() - started
    summary = {
        "family": family,
        "seed": seed,
        "folds": len(folds),
        "macro_f1": mean_std(score["macro_f1"] for score in fold_scores),
        "accuracy": mean_std(score["accuracy"] for score in fold_scores),
        "log_loss": mean_std(score["log_loss"] for score in fold_scores),
        "fold_scores": fold_scores,
        "seconds": round(total_seconds, 3),
        "oof_rows": int(len(predictions)),
        "oof_coverage": int(predictions["dev_index"].nunique()),
        "oof_unique": bool(predictions["dev_index"].is_unique),
    }
    if histories:
        summary["histories"] = histories
    summary["oof_metrics"] = classification_metrics(
        predictions["y_true"], predictions["y_pred"],
        predictions[["prob_low", "prob_medium", "prob_high"]].to_numpy())
    summary["confusion"] = confusion_payload(predictions["y_true"], predictions["y_pred"],
                                             title=f"{family} out-of-fold (development)", partition="dev")
    if summary["oof_rows"] != len(train_frame):
        raise AssertionError(f"{family}: out-of-fold rows {summary['oof_rows']} != development rows {len(train_frame)}")
    if not summary["oof_unique"]:
        raise AssertionError(f"{family}: out-of-fold predictions contain duplicate rows")
    del total_seconds
    return {"summary": summary, "predictions": predictions}


def class_support(frame: pd.DataFrame) -> dict:
    labels = frame[TARGET].astype(str)
    return {label: int((labels == label).sum()) for label in LABELS}


def fit_full_development(train_frame: pd.DataFrame, build: Callable[[], Any], family: str) -> dict:
    """Refit the selected configuration on all development rows."""
    labels = encode_labels(train_frame[TARGET])
    model = build()
    started = time.perf_counter()
    model.fit(train_frame, labels)
    seconds = time.perf_counter() - started
    train_proba = np.asarray(model.predict_proba(train_frame), dtype=float)
    return {
        "family": family,
        "model": model,
        "train_rows": int(len(train_frame)),
        "train_accuracy": float((train_proba.argmax(axis=1) == labels).mean()),
        "train_log_loss": float(classification_metrics(labels, train_proba.argmax(axis=1), train_proba)["log_loss"]),
        "fit_seconds": round(seconds, 3),
    }
