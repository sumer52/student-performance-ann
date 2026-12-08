"""Optuna tuning with fold-local pipelines and auditable study records."""
from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from .evaluation import classification_metrics
from .models import build_model, encode_labels
from .schema import TARGET

optuna.logging.set_verbosity(optuna.logging.WARNING)


def search_space(family: str) -> dict:
    """Predeclared bounded spaces (documented in docs/implementation_plan.md)."""
    return {
        "logistic_regression": ["C", "class_weight"],
        "random_forest": ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "class_weight"],
        "xgboost": ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "reg_lambda"],
        "lightgbm": ["n_estimators", "num_leaves", "max_depth", "learning_rate", "min_child_samples",
                    "subsample", "colsample_bytree", "reg_lambda"],
        "svm": ["C", "gamma"],
        "gradient_boosting": ["n_estimators", "learning_rate", "max_depth", "min_samples_leaf", "subsample"],
        "ann": ["widths", "dropout", "learning_rate", "batch_norm", "l2"],
        "dummy": [],
    }.get(family, [])


def suggest_params(trial: optuna.Trial, family: str, config: dict) -> dict:
    if family == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if family == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 500, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [None, 6, 10, 16, 24]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, None]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if family == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        }
    if family == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
        }
    if family == "svm":
        gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
        params = {"C": trial.suggest_float("C", 0.1, 100.0, log=True), "gamma": gamma}
        if gamma == "auto":
            params["gamma"] = trial.suggest_float("gamma_value", 1e-4, 1.0, log=True)
        return params
    if family == "gradient_boosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        }
    if family == "ann":
        architectures = [tuple(int(value) for value in widths)
                         for widths in config.get("ann", {}).get("architectures", [[32, 16]])]
        index = trial.suggest_int("architecture_index", 0, len(architectures) - 1)
        return {
            "widths": architectures[index],
            "dropout": trial.suggest_float("dropout", 0.0, 0.4),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 5e-3, log=True),
            "batch_norm": trial.suggest_categorical("batch_norm", [False, True]),
            "l2": trial.suggest_float("l2", 1e-6, 1e-2, log=True),
        }
    return {}


def tune_family(family: str, dev_frame: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]],
                *, seed: int, n_trials: int, timeout: int, storage: Path, engineered: bool,
                config: dict, n_jobs: int = 2, study_name: str | None = None) -> dict:
    """Optimise mean development-fold macro F1. Calibration/evaluation rows are never passed in."""
    labels = encode_labels(dev_frame[TARGET])
    study_name = study_name or f"{family}-{seed}"
    storage.parent.mkdir(parents=True, exist_ok=True)
    sampler = TPESampler(seed=seed, multivariate=True)
    study = optuna.create_study(
        study_name=study_name, storage=f"sqlite:///{storage.as_posix()}", load_if_exists=False,
        direction="maximize", sampler=sampler)
    scores_per_trial = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, family, config)
        fold_scores = []
        for fold_index, (train_idx, valid_idx) in enumerate(folds):
            model = build_model(family, params, seed=seed + fold_index, engineered=engineered,
                                config=config, n_jobs=n_jobs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                model.fit(dev_frame.iloc[train_idx], labels[train_idx])
            proba = np.asarray(model.predict_proba(dev_frame.iloc[valid_idx]), dtype=float)
            metrics = classification_metrics(labels[valid_idx], proba.argmax(axis=1), proba)
            fold_scores.append(metrics["macro_f1"])
            trial.report(float(np.mean(fold_scores)), fold_index)
            if trial.should_prune():
                raise optuna.TrialPruned(f"pruned after fold {fold_index}")
        mean_score = float(np.mean(fold_scores))
        trial.set_user_attr("fold_scores", [float(value) for value in fold_scores])
        trial.set_user_attr("resolved_params", {key: (list(value) if isinstance(value, tuple) else value)
                                                for key, value in params.items()})
        scores_per_trial.append(mean_score)
        return mean_score

    started = time.perf_counter()
    budget_exhausted = False
    try:
        study.optimize(objective, n_trials=n_trials, timeout=timeout,
                       catch=(RuntimeError, ValueError), gc_after_trial=True)
    except KeyboardInterrupt:
        budget_exhausted = True
    elapsed = time.perf_counter() - started
    completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == TrialState.PRUNED]
    failed = [t for t in study.trials if t.state == TrialState.FAIL]
    if len(completed) < n_trials:
        budget_exhausted = True
    best = study.best_trial if completed else None
    return {
        "family": family,
        "study_name": study_name,
        "storage": str(storage.relative_to(storage.parents[2])) if len(storage.parents) > 2 else str(storage),
        "sampler": "TPESampler(multivariate=True)",
        "sampler_seed": seed,
        "search_space": search_space(family),
        "trials_requested": n_trials,
        "trials_completed": len(completed),
        "trials_pruned": len(pruned),
        "trials_failed": len(failed),
        "timeout_seconds": timeout,
        "elapsed_seconds": round(elapsed, 2),
        "budget_exhausted": bool(budget_exhausted),
        "budget_note": ("study stopped by the predeclared time/trial budget; recorded, not hidden"
                        if budget_exhausted else "all requested trials completed"),
        "best_params": (best.user_attrs.get("resolved_params") or dict(best.params)) if best else {},
        "best_value": float(best.value) if best else None,
        "best_fold_scores": best.user_attrs.get("fold_scores") if best else None,
        "trials": [
            {"number": trial.number, "state": trial.state.name, "value": trial.value,
             "params": trial.params, "duration_seconds": round((trial.duration.total_seconds()
                                                                if trial.duration else 0.0), 2),
             "fold_scores": trial.user_attrs.get("fold_scores")}
            for trial in study.trials
        ],
        "objective": "mean development-fold macro F1",
        "fit_boundary": "every candidate pipeline is fitted inside each fold's training rows only",
    }
