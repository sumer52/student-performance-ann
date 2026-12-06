import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer

from student_performance import data, splits
from student_performance.features import engineer_frame, feature_list
from student_performance.schema import FEATURE_NAMES, TARGET


def test_target_in_feature_list_is_critical():
    frame = pd.read_csv("data/student_data.csv")
    engineered = engineer_frame(frame)
    engineered["performance_copy"] = frame[TARGET]
    report = data.leakage_audit(engineered, FEATURE_NAMES + ["performance_copy"])
    assert report["critical"], "a target copy in the feature list must be critical"
    preview = engineered[FEATURE_NAMES].copy()
    preview["performance_category"] = frame[TARGET]
    with pytest.raises(ValueError):
        from student_performance.schema import assert_feature_allowlist
        assert_feature_allowlist(list(preview.columns))


def test_duplicate_group_overlap_is_detected(dataset):
    frame = dataset.head(600).copy()
    # Force duplicate predictor vectors into the frame; the split must then keep them together.
    frame.loc[frame.index[1], FEATURE_NAMES] = frame.loc[frame.index[0], FEATURE_NAMES].to_numpy()
    engineered = engineer_frame(frame.reset_index(drop=True))
    manifest, meta = splits.build_split_manifest(
        engineered, feature_list(True), seed=42, calibration=0.15, evaluation=0.15, folds=3,
        strategy="stratified")
    assert meta["group_overlap"]["groups_crossing_partitions"] == 0
    group = manifest[manifest["row_index"].isin([0, 1])]["partition"].nunique()
    assert group == 1
    assert meta["policy_used"].startswith("group-disjoint")


def test_imputation_statistics_ignore_holdout(dataset):
    train = dataset.iloc[:200]
    holdout = dataset.iloc[200:260].copy()
    imputer = SimpleImputer(strategy="median").fit(train[FEATURE_NAMES])
    before = imputer.statistics_.copy()
    holdout["study_hours_per_week"] = 9999.0
    imputer.transform(holdout[FEATURE_NAMES])
    assert np.allclose(before, imputer.statistics_)


def test_fitted_scaler_does_not_move_when_holdout_changes(dataset):
    from sklearn.preprocessing import StandardScaler

    train = dataset.iloc[:300]
    scaler = StandardScaler().fit(engineer_frame(train)[feature_list(True)])
    before = scaler.mean_.copy()
    holdout = dataset.iloc[300:360].copy()
    holdout["attendance_pct"] = 0.0
    scaler.transform(engineer_frame(holdout)[feature_list(True)])
    assert np.allclose(before, scaler.mean_)


def test_single_feature_signal_reports_suspicion(dataset):
    frame = dataset.head(400).copy()
    report = data.univariate_class_signal(frame, FEATURE_NAMES)
    assert len(report) == len(FEATURE_NAMES)
    assert all(0.0 <= item["stump_accuracy"] <= 1.0 for item in report)
    assert all(item["mutual_information"] >= 0 for item in report)


def test_validation_rejects_domain_violations(dataset):
    frame = dataset.head(50).copy()
    frame.loc[0, "attendance_pct"] = 140
    report = data.validate_dataset(frame)
    assert not report["ok"]
    assert any(issue["code"] == "domain_violation" for issue in report["errors"])
