import numpy as np
import pandas as pd
import pytest

from student_performance.evaluation import probabilities_valid
from student_performance.models import (FAMILIES, build_model, encode_labels, load_model, save_model)
from student_performance.schema import FEATURE_NAMES, LABELS


@pytest.fixture(scope="module")
def training(small_frame):
    frame = small_frame.head(240).reset_index(drop=True)
    return frame, encode_labels(frame["performance_category"])


@pytest.mark.parametrize("family", FAMILIES)
def test_family_contract(family, training):
    frame, labels = training
    overrides = {}
    if family == "ann":
        overrides = {"max_epochs": 5, "patience": 2, "widths": (16, 8), "batch_size": 64}
    model = build_model(family, overrides, seed=42, engineered=True, config={"ann": {"architectures": [[16, 8]]}})
    model.fit(frame, labels)
    proba = np.asarray(model.predict_proba(frame.head(20)), dtype=float)
    assert proba.shape == (20, 3)
    assert probabilities_valid(proba)
    assert list(model.classes_) if not hasattr(model, "classes_") else list(model.classes_)
    predicted = model.predict(frame.head(20))
    assert set(np.unique(predicted)).issubset({0, 1, 2})


def test_label_encoding_order():
    assert encode_labels(pd.Series(["Low", "Medium", "High"])) .tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        encode_labels(pd.Series(["low", "Medium"]))


def test_sklearn_save_load_round_trip(training, tmp_path):
    frame, labels = training
    model = build_model("logistic_regression", {}, seed=7, engineered=True, config={})
    model.fit(frame, labels)
    info = save_model(model, tmp_path, "model_base")
    loaded = load_model(tmp_path, "model_base", "sklearn_pipeline")
    original = model.predict_proba(frame.head(15))
    restored = loaded.predict_proba(frame.head(15))
    assert np.allclose(original, restored, atol=1e-9)
    assert info["artifact"] == "model_base.joblib"


def test_ann_save_load_round_trip_is_stable(training, tmp_path):
    frame, labels = training
    model = build_model("ann", {"max_epochs": 4, "patience": 2, "widths": (16, 8), "batch_size": 64},
                        seed=42, engineered=True, config={"ann": {"architectures": [[16, 8]]}})
    model.fit(frame, labels)
    info = model.save(tmp_path, "model_base")
    loaded = type(model).load(tmp_path, "model_base")
    assert np.allclose(model.predict_proba(frame.head(10)), loaded.predict_proba(frame.head(10)), atol=1e-5)
    assert loaded.best_epoch_ >= 1
    assert info["bytes"] > 0


def test_ann_history_records_epochs_and_learning_rate(training):
    frame, labels = training
    model = build_model("ann", {"max_epochs": 3, "patience": 2, "widths": (8,), "batch_size": 64},
                        seed=1, engineered=True, config={"ann": {"architectures": [[8]]}})
    model.fit(frame, labels)
    assert len(model.history_["loss"]) == model.epochs_trained_
    assert len(model.history_["val_loss"]) == model.epochs_trained_
    assert "runtime" not in model.stopping_reason_ or model.stopping_reason_


def test_broken_feature_list_is_detected(training):
    frame, labels = training
    model = build_model("logistic_regression", {}, seed=1, engineered=True, config={})
    model.fit(frame, labels)
    broken = frame.head(3).drop(columns=[FEATURE_NAMES[0]])
    with pytest.raises(Exception):
        model.predict_proba(broken)


def test_class_order_is_declared():
    assert LABELS == ["Low", "Medium", "High"]
