import pytest

from student_performance.schema import (FEATURE_NAMES, LABELS, assert_feature_allowlist, coerce_features,
                                        schema_payload, validate_feature_mapping)


def test_valid_mapping_produces_ordered_floats(feature_row):
    issues = validate_feature_mapping(feature_row)
    assert issues == []
    coerced = coerce_features(feature_row)
    assert list(coerced) == FEATURE_NAMES
    assert all(isinstance(value, float) for value in coerced.values())


def test_missing_and_unknown_fields_are_reported(feature_row):
    missing = dict(feature_row)
    missing.pop(FEATURE_NAMES[0])
    codes = {issue.code for issue in validate_feature_mapping(missing)}
    assert "missing_features" in codes
    extra = {**feature_row, "student_id": 1}
    assert "unknown_features" in {issue.code for issue in validate_feature_mapping(extra)}


def test_domain_violations_and_types(feature_row):
    assert "domain_violation" in {issue.code for issue in
                                  validate_feature_mapping({**feature_row, "attendance_pct": 140})}
    assert "non_finite" in {issue.code for issue in
                            validate_feature_mapping({**feature_row, "sleep_hours_per_day": float("nan")})}
    assert "boolean_value" in {issue.code for issue in
                               validate_feature_mapping({**feature_row, "age": True})}
    assert "non_numeric" in {issue.code for issue in
                             validate_feature_mapping({**feature_row, "age": "unknown"})}
    assert "not_integer" in {issue.code for issue in
                             validate_feature_mapping({**feature_row, "failed_subjects": 1.5})}


def test_numeric_strings_are_accepted(feature_row):
    issues = validate_feature_mapping({**feature_row, "age": " 20 "})
    assert issues == []


def test_coerce_rejects_invalid_input(feature_row):
    with pytest.raises(ValueError):
        coerce_features({**feature_row, "attendance_pct": -1})


def test_allowlist_rejects_target_and_identifiers():
    with pytest.raises(ValueError):
        assert_feature_allowlist(["age", "performance_category"])
    with pytest.raises(ValueError):
        assert_feature_allowlist(["age", "student_id"])
    assert_feature_allowlist(FEATURE_NAMES)


def test_schema_payload_is_versioned_and_ordered():
    payload = schema_payload()
    assert payload["classes"] == LABELS == ["Low", "Medium", "High"]
    assert payload["schema_version"]
    assert [entry["name"] for entry in payload["features"]] == FEATURE_NAMES
    assert payload["id_column"]["accepted"] is False
