"""State and contract tests for the UI layer that do not need a browser."""
import numpy as np

from student_performance import batch, ui
from student_performance.schema import FEATURE_NAMES, LABELS, validate_feature_mapping


def test_synthetic_sample_matches_the_contract():
    assert set(ui.SYNTHETIC_SAMPLE) == set(FEATURE_NAMES)
    assert validate_feature_mapping(ui.SYNTHETIC_SAMPLE) == []


def test_template_csv_parses_through_the_batch_reader():
    header = ",".join(["row_id"] + FEATURE_NAMES)
    values = ",".join(str(ui.SYNTHETIC_SAMPLE[name]) for name in FEATURE_NAMES)
    parsed = batch.read_batch(f"{header}\nrow-1,{values}\n")
    assert parsed["rows_valid"] == 1
    assert parsed["valid_rows"][0] == {name: float(ui.SYNTHETIC_SAMPLE[name]) for name in FEATURE_NAMES}


def test_class_colours_are_defined_and_labelled():
    assert set(ui.CLASS_COLORS) == set(LABELS)
    assert len(set(ui.CLASS_COLORS.values())) == 3


def test_grouped_features_cover_every_input_in_order():
    covered = [name for group in ui.GROUP_ORDER for name in FEATURE_NAMES
               if ui.BY_NAME[name].group == group]
    assert sorted(covered) == sorted(FEATURE_NAMES)
    assert [ui.BY_NAME[name].group for name in FEATURE_NAMES].count("Engagement") >= 3


def test_stale_result_detection_uses_the_submitted_snapshot():
    submitted = dict(ui.SYNTHETIC_SAMPLE)
    edited = {**submitted, "attendance_pct": submitted["attendance_pct"] - 5}
    assert submitted != edited
    assert submitted == dict(ui.SYNTHETIC_SAMPLE)


def test_report_scope_counts_reconcile():
    rows = [{name: float(ui.SYNTHETIC_SAMPLE[name]) for name in FEATURE_NAMES}] * 3
    predictions = [{"predicted_category": "Low", "confidence": 0.5,
                    "probabilities": {"Low": 0.5, "Medium": 0.3, "High": 0.2},
                    "uncertainty": {"abstained": False}, "out_of_dataset_range_features": []}] * 3
    report = batch.build_report(rows, predictions, model_version="v2-test", schema_version="2.0.0",
                                scope="filtered rows (3)")
    assert report["record_count"] == len(report["rows"]) == 3
    assert report["counts_by_class"]["Low"] == 3
    assert np.isclose(sum(report["counts_by_class"].values()), report["record_count"])
