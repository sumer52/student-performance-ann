import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_performance.bundle import (BundleError, activate, active_pointer, create_bundle,
                                        list_bundles, load_bundle, rollback, verify_bundle)
from student_performance.calibration import CalibratedModel, TemperatureCalibrator
from student_performance.features import feature_list
from student_performance.models import build_model, encode_labels
from student_performance.schema import FEATURE_NAMES


def _fit(frame: pd.DataFrame):
    model = build_model("logistic_regression", {"C": 1.0}, seed=42, engineered=True, config={})
    labels = encode_labels(frame["performance_category"])
    model.fit(frame, labels)
    labels_array = labels
    calibrator = TemperatureCalibrator().fit(model.predict_proba(frame), labels_array)
    return CalibratedModel(model, calibrator, family="logistic_regression",
                           feature_names=feature_list(True), engineered=True)


def _bundle(directory: Path, frame: pd.DataFrame, run_id: str = "test-run") -> dict:
    return create_bundle(
        directory, model=_fit(frame), family="logistic_regression", params={"C": 1.0}, run_id=run_id,
        dataset_sha256="deadbeef", split_manifest_sha256="cafebabe", config_hash="cfg",
        training_rows=len(frame), selection={"rule": "test"}, evaluation={"macro_f1": 0.5},
        imputer={"statistics": {name: 0.0 for name in FEATURE_NAMES}}, reference={"features": {}},
        training_bounds={}, artifacts={})


def test_bundle_round_trip(small_frame, tmp_path):
    manifest = _bundle(tmp_path / "v2.0.0-test", small_frame)
    verified = verify_bundle(tmp_path / "v2.0.0-test")
    assert verified["model_version"] == manifest["model_version"]
    assert verified["class_order"] == ["Low", "Medium", "High"]
    assert set(verified["files"]) >= {"model_base.joblib", "model_calibrator.joblib", "schema.json"}
    model, loaded = load_bundle(tmp_path / "v2.0.0-test")
    proba = model.predict_proba(small_frame.head(5))
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert list(loaded["features"]) == FEATURE_NAMES


def test_tampered_artifact_fails_verification(small_frame, tmp_path):
    directory = tmp_path / "v2.0.0-tamper"
    _bundle(directory, small_frame)
    target = directory / "schema.json"
    target.write_text(target.read_text() + "\n", encoding="utf-8")
    with pytest.raises(BundleError, match="checksum"):
        verify_bundle(directory)


def test_missing_component_fails(small_frame, tmp_path):
    directory = tmp_path / "v2.0.0-missing"
    _bundle(directory, small_frame)
    (directory / "model_calibrator.joblib").unlink()
    with pytest.raises(BundleError):
        verify_bundle(directory)


def test_incompatible_schema_fails(small_frame, tmp_path):
    directory = tmp_path / "v2.0.0-schema"
    _bundle(directory, small_frame)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["bundle_schema"] = "0.0.1"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="schema"):
        verify_bundle(directory)


def test_activate_and_rollback(small_frame, tmp_path):
    first = tmp_path / "v2.0.0-first"
    second = tmp_path / "v2.0.0-second"
    _bundle(first, small_frame, "first")
    _bundle(second, small_frame, "second")
    activate(tmp_path, first)
    assert active_pointer(tmp_path)["path"] == "v2.0.0-first"
    activate(tmp_path, second)
    assert active_pointer(tmp_path)["path"] == "v2.0.0-second"
    result = rollback(tmp_path, "v2.0.0-first")
    assert result["rolled_back_to"].endswith("first")
    assert active_pointer(tmp_path)["path"] == "v2.0.0-first"
    assert len(list_bundles(tmp_path)) == 2


def test_corrupt_pointer_raises(small_frame, tmp_path):
    (tmp_path / "active.json").write_text("{not json")
    with pytest.raises(BundleError):
        active_pointer(tmp_path)
