import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from student_performance.batch import (BatchError, build_report, read_batch, sanitize_cell)
from student_performance.schema import FEATURE_NAMES, LABELS


def _csv(rows: list[dict], columns: list[str] | None = None) -> str:
    columns = columns or ["row_id"] + FEATURE_NAMES
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join(str(row.get(column, "")) for column in columns))
    return "\n".join(lines) + "\n"


def _rows(frame, n=3):
    return [{name: float(row[name]) for name in FEATURE_NAMES}
            for _, row in frame.head(n).iterrows()]


def test_valid_file_is_accepted(dataset):
    parsed = read_batch(_csv(_rows(dataset)))
    assert parsed["rows_valid"] == 3
    assert parsed["status"] == "complete"
    assert parsed["rows_rejected"] == 0
    assert parsed["correlation_id"]


def test_reordered_headers_are_mapped_by_name(dataset):
    columns = ["row_id"] + list(reversed(FEATURE_NAMES))
    parsed = read_batch(_csv(_rows(dataset), columns))
    assert parsed["columns_reordered"] is True
    assert parsed["rows_valid"] == 3
    assert list(parsed["valid_rows"][0]) == FEATURE_NAMES


def test_duplicate_and_unknown_columns_are_rejected(dataset):
    with pytest.raises(BatchError):
        read_batch(_csv(_rows(dataset), ["row_id"] + FEATURE_NAMES + ["age"]))
    with pytest.raises(BatchError):
        read_batch(_csv(_rows(dataset), ["row_id"] + FEATURE_NAMES + ["grade"]))


def test_empty_and_invalid_files_are_rejected():
    with pytest.raises(BatchError):
        read_batch("")
    with pytest.raises(BatchError):
        read_batch("age,attendance_pct\n")
    with pytest.raises(BatchError):
        read_batch(b"\xff\xfe\x00bad")


def test_row_errors_reject_file_by_default(dataset):
    payload = _csv(_rows(dataset) + [{name: 1.0 for name in FEATURE_NAMES} | {"attendance_pct": 250.0}])
    with pytest.raises(BatchError) as caught:
        read_batch(payload)
    assert "row" in str(caught.value).lower()


def test_partial_mode_is_explicit(dataset):
    bad = {name: 1.0 for name in FEATURE_NAMES} | {"attendance_pct": 250.0}
    payload = _csv(_rows(dataset) + [bad])
    parsed = read_batch(payload, partial=True)
    assert parsed["status"] == "partial"
    assert parsed["rows_valid"] == 3 and parsed["rows_rejected"] == 1
    assert parsed["partial"] is True


def test_row_and_size_limits(dataset):
    payload = _csv(_rows(dataset, 5))
    with pytest.raises(BatchError):
        read_batch(payload, max_rows=2)
    with pytest.raises(BatchError):
        read_batch(payload, max_bytes=20)


def test_report_escapes_formulas_and_reconciles(dataset):
    rows = _rows(dataset)
    predictions = []
    for index, _ in enumerate(rows):
        predictions.append({
            "predicted_category": LABELS[index % 3], "confidence": 0.5,
            "probabilities": {label: (0.5 if label == LABELS[index % 3] else 0.25) for label in LABELS},
            "uncertainty": {"abstained": False}, "out_of_dataset_range_features": [],
        })
    assert sanitize_cell("=1+1") == "'=1+1"
    report = build_report(rows, predictions, model_version="v2-test", schema_version="2.0.0")
    assert report["record_count"] == len(rows)
    assert sum(report["counts_by_class"].values()) == len(rows)
    header = report["csv"].splitlines()[0].split(",")
    assert header[0] == "row"
    assert len(report["csv"].splitlines()) == len(rows) + 1
    assert json.loads(json.dumps({k: v for k, v in report.items() if k != "csv"}))["model_version"] == "v2-test"


def test_report_scope_carries_model_version(dataset):
    rows = _rows(dataset, 1)
    predictions = [{"predicted_category": "Low", "confidence": 0.4,
                    "probabilities": {"Low": 0.4, "Medium": 0.3, "High": 0.3},
                    "uncertainty": {"abstained": True}, "out_of_dataset_range_features": ["age"]}]
    report = build_report(rows, predictions, model_version="v2-test", schema_version="2.0.0",
                          scope="filtered rows (1)")
    assert report["rows"][0]["abstained"] is True
    assert report["rows"][0]["range_flag"] == "age"
    assert report["scope"].startswith("filtered")
