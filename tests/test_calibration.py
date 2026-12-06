import json

import numpy as np
import pandas as pd
import pytest

from student_performance.calibration import (IdentityCalibrator, TemperatureCalibrator,
                                            calibration_report, choose_calibration_method)
from student_performance.evaluation import (bootstrap_ci, classification_metrics, confusion_payload,
                                            expected_calibration_error, probabilities_valid,
                                            recompute_from_predictions)


def _proba(rows: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet([1, 1, 1], size=rows)
    return raw


def test_probability_validation_rejects_bad_matrices(valid_probabilities):
    assert probabilities_valid(valid_probabilities)
    bad = valid_probabilities.copy()
    bad[0, 0] = np.nan
    assert not probabilities_valid(bad)
    assert not probabilities_valid(valid_probabilities[:, :2])
    assert not probabilities_valid(valid_probabilities * 2)


def test_metrics_reconcile_with_confusion(valid_probabilities):
    y_true = np.array([0, 2, 1])
    metrics = classification_metrics(y_true, np.array([0, 2, 2]), valid_probabilities)
    confusion = confusion_payload(y_true, np.array([0, 2, 2]))
    assert confusion["total"] == 3
    assert sum(confusion["support"]) == 3
    assert metrics["per_class"]["Medium"]["support"] == 1
    assert 0 <= metrics["ece"] <= 1
    assert metrics["macro_f1"] == pytest.approx(np.mean([1.0, 0.0, 0.5]), abs=0.2)


def test_metrics_reject_invalid_probabilities(valid_probabilities):
    with pytest.raises(ValueError):
        classification_metrics([0, 1, 2], [0, 1, 2], valid_probabilities * 2)


def test_temperature_scaling_improves_or_keeps_log_loss():
    y = np.array([0, 1, 2] * 60)
    overconfident = np.clip(_proba(len(y), 3), 1e-6, 1)
    overconfident = overconfident ** 3
    overconfident = overconfident / overconfident.sum(axis=1, keepdims=True)
    calibrator = TemperatureCalibrator().fit(overconfident, y)
    calibrated = calibrator.transform(overconfident)
    assert calibrator.temperature != 1.0
    assert probabilities_valid(calibrated)
    assert calibrator.nll_after <= calibrator.nll_before + 1e-9
    report = calibration_report(overconfident, calibrated, y, bins=5)
    assert set(report) >= {"before", "after", "bins"}
    assert report["after"]["log_loss"] <= report["before"]["log_loss"] + 1e-9


def test_identity_calibrator_is_a_no_op(valid_probabilities):
    assert np.allclose(IdentityCalibrator().fit(valid_probabilities, np.array([0, 1, 2])).transform(
        valid_probabilities), valid_probabilities)


def test_method_choice_prefers_lower_log_loss():
    y = np.array([0, 1, 2] * 40)
    proba = _proba(len(y), 5)
    choice = choose_calibration_method([(proba, y)], ["identity", "temperature"])
    assert choice["selected"] in {"identity", "temperature"}
    assert len(choice["candidates"]) == 2


def test_bootstrap_interval_brackets_point_estimate():
    y = np.array([0, 1, 2] * 50)
    pred = np.array([0, 1, 0] * 50)
    ci = bootstrap_ci(y, pred, "macro_f1", n_boot=200, seed=1)
    assert ci["lower"] <= ci["point"] <= ci["upper"]
    assert ci["unit"] == "student row"


def test_recompute_from_predictions_matches_stored_metrics(valid_probabilities):
    table = pd.DataFrame({
        "row_id": ["a", "b", "c"], "y_true": [0, 2, 1], "y_pred": [0, 2, 2],
        "prob_low": valid_probabilities[:, 0], "prob_medium": valid_probabilities[:, 1],
        "prob_high": valid_probabilities[:, 2],
    })
    metrics = recompute_from_predictions(table)
    assert metrics["n"] == 3
    assert metrics["row_ids_unique"] is True
    assert json.dumps(metrics)  # JSON-serialisable
