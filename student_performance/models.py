"""Model registry, controlled ANN experiments and artifact serialisation.

Every family is built through one adapter so folds, label order and metric
definitions are identical. Learned transforms (imputation, scaling) live inside
each family's pipeline and are fitted on that fold's training rows only.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import EngineeredFeatures, ENGINEERED_SPECS
from .schema import FEATURE_NAMES, LABELS

N_CLASSES = len(LABELS)
CLASS_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
FAMILIES = ["dummy", "logistic_regression", "random_forest", "xgboost", "lightgbm", "svm",
            "gradient_boosting", "ann"]

FAMILY_LABELS = {
    "dummy": "Dummy (majority class)",
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "svm": "Support Vector Machine (RBF)",
    "gradient_boosting": "Gradient Boosting (scikit-learn)",
    "ann": "Feed-forward ANN (TensorFlow/Keras)",
}

NEEDS_SCALING = {"logistic_regression", "svm"}


def encode_labels(series: pd.Series) -> np.ndarray:
    unknown = sorted(set(series.astype(str)) - set(LABELS))
    if unknown:
        raise ValueError(f"unexpected labels: {unknown}")
    return series.map(CLASS_TO_INDEX).to_numpy(dtype=int)


# --------------------------------------------------------------------------- ANN
class NeuralPipeline(BaseEstimator, ClassifierMixin):
    """Median imputation -> standardisation -> feed-forward network.

    All fitted state (imputer statistics, scaler statistics, weights) is created on
    the training rows handed to `fit`. The early-stopping split is carved out of
    those training rows only.
    """

    def __init__(self, widths: tuple[int, ...] = (32, 16), dropout: float = 0.15,
                 batch_norm: bool = False, optimizer: str = "adam", learning_rate: float = 1e-3,
                 batch_size: int = 128, max_epochs: int = 120, patience: int = 12,
                 lr_patience: int = 5, seed: int = 42, l2: float = 0.0,
                 engineered: bool = True, internal_val_fraction: float = 0.15):
        self.widths = tuple(int(width) for width in widths)
        self.dropout = float(dropout)
        self.batch_norm = bool(batch_norm)
        self.optimizer = str(optimizer)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.lr_patience = int(lr_patience)
        self.seed = int(seed)
        self.l2 = float(l2)
        self.engineered = bool(engineered)
        self.internal_val_fraction = float(internal_val_fraction)

    # -- construction -----------------------------------------------------
    def _build_model(self):
        import tensorflow as tf

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.seed)
        layers = [tf.keras.layers.Input(shape=(self.n_features_in_,), name="student_features")]
        for index, width in enumerate(self.widths, start=1):
            layers.append(tf.keras.layers.Dense(width, activation="relu", name=f"hidden_{index}",
                                                kernel_regularizer=tf.keras.regularizers.l2(self.l2) if self.l2 else None))
            if self.batch_norm:
                layers.append(tf.keras.layers.BatchNormalization(name=f"batch_norm_{index}"))
            if self.dropout > 0:
                layers.append(tf.keras.layers.Dropout(self.dropout, name=f"dropout_{index}"))
        layers.append(tf.keras.layers.Dense(N_CLASSES, activation="softmax", name="class_probabilities"))
        model = tf.keras.Sequential(layers, name="student_performance_ann")
        optimizers = {
            "adam": lambda: tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            "sgd": lambda: tf.keras.optimizers.SGD(learning_rate=self.learning_rate, momentum=0.9),
            "rmsprop": lambda: tf.keras.optimizers.RMSprop(learning_rate=self.learning_rate),
        }
        if self.optimizer not in optimizers:
            raise ValueError(f"unsupported optimizer: {self.optimizer}")
        model.compile(optimizer=optimizers[self.optimizer](),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    # -- sklearn API ------------------------------------------------------
    def fit(self, X: Any, y: Any = None) -> "NeuralPipeline":
        import tensorflow as tf
        from sklearn.model_selection import train_test_split

        frame = _as_frame(X)
        raw = frame[FEATURE_NAMES].astype(float)
        self.engineer_ = EngineeredFeatures(self.engineered).fit(raw)
        self.imputer_ = SimpleImputer(strategy="median").fit(self.engineer_.transform(raw))
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(self.engineer_.transform(raw)))
        matrix = self.scaler_.transform(self.imputer_.transform(self.engineer_.transform(raw)))
        labels = np.asarray(y, dtype=int)
        self.classes_ = np.arange(N_CLASSES)
        self.n_features_in_ = matrix.shape[1]

        train_x, val_x, train_y, val_y = train_test_split(
            matrix, labels, test_size=self.internal_val_fraction, random_state=self.seed, stratify=labels)
        self.model_ = self._build_model()
        lr_log = tf.keras.callbacks.LearningRateScheduler(
            lambda epoch, lr: float(tf.keras.backend.get_value(lr)), verbose=0)
        early = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.patience, min_delta=1e-4,
            restore_best_weights=True, verbose=0)
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=self.lr_patience, min_lr=1e-5, verbose=0)
        started = time.perf_counter()
        history = self.model_.fit(
            train_x, train_y, validation_data=(val_x, val_y), epochs=self.max_epochs,
            batch_size=min(self.batch_size, max(len(train_x) // 2, 8)), verbose=0, shuffle=True,
            callbacks=[early, reduce_lr, lr_log])
        self.fit_seconds_ = time.perf_counter() - started
        self.history_ = {key: [float(value) for value in values] for key, values in history.history.items()}
        self.history_["learning_rate"] = [float(value) for value in
                                          history.history.get("learning_rate", [self.learning_rate] * len(history.history["loss"]))]
        self.epochs_trained_ = len(self.history_["loss"])
        self.best_epoch_ = int(getattr(early, "best_epoch", self.epochs_trained_ - 1)) + 1
        self.stopped_early_ = self.epochs_trained_ < self.max_epochs
        self.stopping_reason_ = (
            f"early stopping on val_loss after {self.patience} epochs without improvement"
            if self.stopped_early_ else f"reached max_epochs={self.max_epochs}")
        self.internal_val_rows_ = int(len(val_x))
        self.train_rows_ = int(len(train_x))
        return self

    def _matrix(self, X: Any) -> np.ndarray:
        raw = _as_frame(X)[FEATURE_NAMES].astype(float)
        return self.scaler_.transform(self.imputer_.transform(self.engineer_.transform(raw))).astype("float32")

    def predict_proba(self, X: Any) -> np.ndarray:
        probabilities = self.model_.predict(self._matrix(X), verbose=0)
        return np.asarray(probabilities, dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def get_params(self, deep: bool = True) -> dict:
        return {
            "widths": self.widths, "dropout": self.dropout, "batch_norm": self.batch_norm,
            "optimizer": self.optimizer, "learning_rate": self.learning_rate,
            "batch_size": self.batch_size, "max_epochs": self.max_epochs, "patience": self.patience,
            "lr_patience": self.lr_patience, "seed": self.seed, "l2": self.l2,
            "engineered": self.engineered,
        }

    def set_params(self, **params: Any) -> "NeuralPipeline":
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"unknown ANN parameter: {key}")
            setattr(self, key, value)
        return self

    # -- serialisation ----------------------------------------------------
    def save(self, directory: Path, stem: str = "ann") -> dict:
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / f"{stem}.keras"
        self.model_.save(model_path)
        prep_path = directory / f"{stem}_prep.joblib"
        joblib.dump({"engineer": self.engineer_, "imputer": self.imputer_, "scaler": self.scaler_}, prep_path)
        payload = {
            "kind": "ann_pipeline",
            "config": self.get_params(),
            "imputer_statistics": {name: float(value) for name, value in
                                   zip(self.engineer_.get_feature_names_out(), self.imputer_.statistics_)},
            "scaler_mean": [float(v) for v in self.scaler_.mean_],
            "scaler_scale": [float(v) for v in self.scaler_.scale_],
            "feature_names": list(self.engineer_.get_feature_names_out()),
            "engineered_specs": ENGINEERED_SPECS if self.engineered else [],
            "classes": LABELS,
            "epochs_trained": self.epochs_trained_,
            "best_epoch": self.best_epoch_,
            "fit_seconds": self.fit_seconds_,
            "history": self.history_,
            "stopping_reason": self.stopping_reason_,
        }
        (directory / f"{stem}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return {"weights": model_path.name, "meta": f"{stem}.json", "preprocessing": prep_path.name,
                "bytes": model_path.stat().st_size + prep_path.stat().st_size}

    @classmethod
    def load(cls, directory: Path, stem: str = "ann") -> "NeuralPipeline":
        import tensorflow as tf

        payload = json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))
        instance = cls(**payload["config"])
        instance.model_ = tf.keras.models.load_model(directory / f"{stem}.keras", compile=False)
        prep = joblib.load(directory / f"{stem}_prep.joblib")
        instance.engineer_ = prep["engineer"]
        instance.imputer_ = prep["imputer"]
        instance.scaler_ = prep["scaler"]
        instance.engineer_.feature_names_out_ = payload["feature_names"]
        instance.classes_ = np.arange(N_CLASSES)
        instance.n_features_in_ = len(payload["feature_names"])
        instance.history_ = payload.get("history", {})
        instance.epochs_trained_ = payload.get("epochs_trained", 0)
        instance.best_epoch_ = payload.get("best_epoch", 0)
        return instance


def _as_frame(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X), columns=FEATURE_NAMES)


# ------------------------------------------------------------------- classical
def _classical_estimator(family: str, params: dict, seed: int, n_jobs: int = 2):
    p = dict(params)
    if family == "dummy":
        return DummyClassifier(strategy=p.get("strategy", "most_frequent"), random_state=seed)
    if family == "logistic_regression":
        return LogisticRegression(
            C=float(p.get("C", 1.0)), max_iter=int(p.get("max_iter", 3000)), solver="lbfgs",
            class_weight=p.get("class_weight"), random_state=seed)
    if family == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 300)), max_depth=p.get("max_depth"),
            min_samples_leaf=int(p.get("min_samples_leaf", 1)), max_features=p.get("max_features", "sqrt"),
            class_weight=p.get("class_weight"), n_jobs=n_jobs, random_state=seed)
    if family == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            n_estimators=int(p.get("n_estimators", 300)), max_depth=int(p.get("max_depth", 4)),
            learning_rate=float(p.get("learning_rate", 0.1)), subsample=float(p.get("subsample", 0.9)),
            colsample_bytree=float(p.get("colsample_bytree", 0.9)), reg_lambda=float(p.get("reg_lambda", 1.0)),
            min_child_weight=float(p.get("min_child_weight", 1.0)), objective="multi:softprob",
            num_class=N_CLASSES, tree_method="hist", n_jobs=n_jobs, random_state=seed,
            eval_metric="mlogloss", verbosity=0)
    if family == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 300)), num_leaves=int(p.get("num_leaves", 31)),
            max_depth=int(p.get("max_depth", -1)), learning_rate=float(p.get("learning_rate", 0.1)),
            min_child_samples=int(p.get("min_child_samples", 20)), subsample=float(p.get("subsample", 1.0)),
            subsample_freq=1 if float(p.get("subsample", 1.0)) < 1.0 else 0,
            colsample_bytree=float(p.get("colsample_bytree", 1.0)), reg_lambda=float(p.get("reg_lambda", 0.0)),
            class_weight=p.get("class_weight"), n_jobs=n_jobs, random_state=seed, verbosity=-1)
    if family == "svm":
        return SVC(C=float(p.get("C", 1.0)), gamma=p.get("gamma", "scale"), kernel="rbf",
                   probability=True, random_state=seed)
    if family == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=int(p.get("n_estimators", 200)), learning_rate=float(p.get("learning_rate", 0.1)),
            max_depth=int(p.get("max_depth", 3)), min_samples_leaf=int(p.get("min_samples_leaf", 1)),
            subsample=float(p.get("subsample", 1.0)), random_state=seed)
    raise ValueError(f"unknown model family: {family}")


def build_model(family: str, params: dict | None = None, *, seed: int = 42, engineered: bool = True,
                config: dict | None = None, n_jobs: int = 2):
    """Build one fitted-state-free model with the shared preprocessing contract."""
    params = dict(params or {})
    if family == "ann":
        ann_cfg = dict((config or {}).get("ann", {}))
        merged = {
            "widths": tuple(params.get("widths", ann_cfg.get("architectures", [[32, 16]])[0])),
            "dropout": params.get("dropout", ann_cfg.get("dropout", 0.15)),
            "batch_norm": params.get("batch_norm", ann_cfg.get("batch_norm", False)),
            "optimizer": params.get("optimizer", ann_cfg.get("optimizer", "adam")),
            "learning_rate": params.get("learning_rate", ann_cfg.get("learning_rate", 0.001)),
            "batch_size": params.get("batch_size", ann_cfg.get("batch_size", 128)),
            "max_epochs": params.get("max_epochs", ann_cfg.get("max_epochs", 120)),
            "patience": params.get("patience", ann_cfg.get("early_stopping_patience", 12)),
            "lr_patience": params.get("lr_patience", ann_cfg.get("reduce_lr_patience", 5)),
            "l2": params.get("l2", 0.0), "seed": seed, "engineered": engineered,
        }
        return NeuralPipeline(**merged)
    estimator = _classical_estimator(family, params, seed, n_jobs)
    steps: list[tuple[str, Any]] = [
        ("engineer", EngineeredFeatures(engineered)),
        ("impute", SimpleImputer(strategy="median")),
    ]
    if family in NEEDS_SCALING:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def family_requires_scaling(family: str) -> bool:
    return family in NEEDS_SCALING


def save_model(model: Any, directory: Path, stem: str) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    if isinstance(model, NeuralPipeline):
        return model.save(directory, stem)
    path = directory / f"{stem}.joblib"
    joblib.dump(model, path)
    return {"artifact": path.name, "bytes": path.stat().st_size}


def load_model(directory: Path, stem: str, kind: str) -> Any:
    if kind == "ann_pipeline":
        return NeuralPipeline.load(directory, stem)
    path = directory / f"{stem}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"model artifact missing: {path}")
    return joblib.load(path)


def model_size_bytes(model: Any, directory: Path | None = None, stem: str = "model") -> int:
    if directory is not None:
        files = list(directory.glob(f"{stem}.*"))
        return int(sum(path.stat().st_size for path in files))
    if isinstance(model, NeuralPipeline):
        return int(sum(np.prod(weight.shape) for weight in model.model_.get_weights()) * 4)
    return int(sum(len(value.flatten()) * 8 for value in (model.__dict__.values() if hasattr(model, "__dict__") else [])))


def estimator_params(family: str, model: Any) -> dict:
    """Serialisable parameters of the fitted estimator (never includes data)."""
    if family == "ann":
        return model.get_params()
    if hasattr(model, "named_steps"):
        final = model.named_steps["model"]
        return {key: _plain(value) for key, value in final.get_params(deep=False).items()}
    return {}


@dataclass
class FitResult:
    family: str
    seed: int
    params: dict
    metrics: dict
    seconds: float
    model: Any = None
    extra: dict = field(default_factory=dict)


def _plain(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    if isinstance(value, (np.integer, np.floating)):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)
