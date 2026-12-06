"""End-to-end smoke: validate -> split -> fit -> export bundle -> reload -> infer."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_performance import data, splits
from student_performance.bundle import create_bundle, verify_bundle
from student_performance.calibration import CalibratedModel, IdentityCalibrator
from student_performance.features import engineer_frame, feature_list
from student_performance.models import build_model, encode_labels
from student_performance.schema import FEATURE_NAMES, LABELS, TARGET
from student_performance.service import PredictionService


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_end_to_end_bundle_and_service(dataset, tmp_path):
    frame = dataset.head(600).reset_index(drop=True)
    validation = data.validate_dataset(frame)
    assert validation["ok"]

    engineered = engineer_frame(frame)
    manifest, meta = splits.build_split_manifest(engineered, feature_list(True), 42, 0.15, 0.15, 3,
                                                 "stratified", "sha-test")
    partitions = splits.subsets(engineered, manifest)
    dev = partitions["dev"]
    assert len(partitions["evaluation"]) > 0

    model = build_model("logistic_regression", {"C": 0.5}, seed=42, engineered=True, config={})
    model.fit(dev, encode_labels(dev[TARGET]))
    calibrated = CalibratedModel(model, IdentityCalibrator().fit(
        model.predict_proba(dev), encode_labels(dev[TARGET])),
        family="logistic_regression", feature_names=feature_list(True), engineered=True)

    models_root = tmp_path / "models"
    version_dir = models_root / "v2.0.0-e2e"
    create_bundle(version_dir, model=calibrated, family="logistic_regression", params={"C": 0.5},
                  run_id="e2e", dataset_sha256="sha-test", split_manifest_sha256=meta["manifest_sha256"],
                  config_hash="cfg", training_rows=len(dev), selection={}, evaluation={},
                  imputer={"statistics": {}}, reference={"features": {}}, training_bounds={}, artifacts={})
    assert verify_bundle(version_dir)["model_version"] == "v2.0.0-e2e"

    from student_performance import bundle as bundle_module
    bundle_module.activate(models_root, version_dir)
    service = PredictionService(models_root=models_root, allow_legacy=False)
    status = service.status()
    assert status["ready"] and status["mode"] == "bundle"

    row = {name: float(partitions["evaluation"].iloc[0][name]) for name in FEATURE_NAMES}
    prediction = service.predict(row)
    assert prediction["predicted_category"] in LABELS
    assert abs(sum(prediction["probabilities"].values()) - 1.0) < 1e-6
    assert prediction["model_version"] == "v2.0.0-e2e"

    offline = calibrated.predict_proba(pd.DataFrame([row], columns=FEATURE_NAMES))[0]
    assert np.allclose([prediction["probabilities"][label] for label in LABELS], offline, atol=1e-9)

    with pytest.raises(ValueError):
        service.predict({**row, "extra": 1})
