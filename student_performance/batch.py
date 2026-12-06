"""Batch CSV ingestion and downloadable prediction reports."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .schema import FEATURE_NAMES, LABELS, validate_feature_mapping

OPTIONAL_COLUMNS = {"row_id"}
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class BatchError(ValueError):
    def __init__(self, message: str, issues: list[dict] | None = None):
        super().__init__(message)
        self.issues = issues or []


def sanitize_cell(value: Any) -> Any:
    """Neutralise spreadsheet formula injection while keeping the visible value."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def read_batch(payload: bytes | str, *, max_rows: int = 5000, max_bytes: int = 2_000_000,
               partial: bool = False) -> dict:
    """Validate an uploaded CSV. Rejects the file by default; partial mode is explicit."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    if len(raw) > max_bytes:
        raise BatchError(f"file is larger than the {max_bytes} byte limit")
    if not raw.strip():
        raise BatchError("file is empty")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BatchError("file must be UTF-8 encoded text") from exc
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration as exc:
        raise BatchError("file has no header row") from exc
    header = [name.strip() for name in header]
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise BatchError(f"duplicate header columns: {duplicates}")
    unknown = [name for name in header if name not in FEATURE_NAMES and name not in OPTIONAL_COLUMNS]
    missing = [name for name in FEATURE_NAMES if name not in header]
    if unknown:
        raise BatchError(f"unapproved columns: {unknown}; allowed optional columns are {sorted(OPTIONAL_COLUMNS)}")
    if missing:
        raise BatchError(f"missing required columns: {missing}")

    frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    if len(frame) > max_rows:
        raise BatchError(f"file has {len(frame)} rows; the limit is {max_rows}")
    reordered = header != FEATURE_NAMES + [name for name in header if name in OPTIONAL_COLUMNS]
    row_status = []
    valid_rows = []
    for position, (_, row) in enumerate(frame.iterrows()):
        raw_values = {name: row[name] for name in FEATURE_NAMES}
        issues = validate_feature_mapping({name: (value if value != "" else None)
                                           for name, value in raw_values.items()})
        record = {"row": position + 1, "ok": not issues,
                  "errors": [issue.message for issue in issues],
                  "codes": [issue.code for issue in issues]}
        row_status.append(record)
        if not issues:
            valid_rows.append({name: float(raw_values[name]) for name in FEATURE_NAMES})
    rejected = [record for record in row_status if not record["ok"]]
    if rejected and not partial:
        raise BatchError(f"{len(rejected)} row(s) failed validation; nothing was processed",
                         issues=rejected[:50])
    return {
        "rows_received": int(len(frame)),
        "rows_valid": int(len(valid_rows)),
        "rows_rejected": int(len(rejected)),
        "status": "complete" if not rejected else "partial",
        "partial": bool(partial and rejected),
        "row_status": row_status,
        "valid_rows": valid_rows,
        "row_ids": [row.get("row_id") or f"row-{position + 1}"
                    for position, (_, row) in enumerate(frame.iterrows())],
        "columns_reordered": bool(reordered),
        "correlation_id": hashlib.sha256(raw).hexdigest()[:16],
        "limits": {"max_rows": max_rows, "max_bytes": max_bytes},
    }


def build_report(rows: list[dict], predictions: list[dict], *, model_version: str,
                 schema_version: str, scope: str = "all_valid_rows",
                 include_inputs: bool = False) -> dict:
    """CSV + JSON report; row order is preserved and cell formulas are escaped."""
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must be the same length")
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    json_rows = []
    for index, (row, prediction) in enumerate(zip(rows, predictions)):
        entry = {
            "row": index + 1,
            "predicted_category": prediction["predicted_category"],
            "confidence": round(float(prediction["confidence"]), 6),
            **{f"prob_{label.lower()}": round(float(prediction["probabilities"][label]), 6) for label in LABELS},
            "abstained": bool(prediction["uncertainty"]["abstained"]),
            "range_flag": ",".join(prediction["out_of_dataset_range_features"]),
            "model_version": model_version,
            "schema_version": schema_version,
            "report_timestamp_utc": timestamp,
        }
        if include_inputs:
            entry.update({name: row[name] for name in FEATURE_NAMES})
        json_rows.append(entry)

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    fieldnames = list(json_rows[0].keys()) if json_rows else ["row", "predicted_category"]
    writer.writerow(fieldnames)
    for entry in json_rows:
        writer.writerow([sanitize_cell(entry[name]) for name in fieldnames])
    counts = {label: sum(1 for entry in json_rows if entry["predicted_category"] == label) for label in LABELS}
    return {
        "scope": scope,
        "record_count": len(json_rows),
        "counts_by_class": counts,
        "rows": json_rows,
        "csv": buffer.getvalue(),
        "model_version": model_version,
        "schema_version": schema_version,
        "timestamp_utc": timestamp,
        "caveat": ("Educational prototype. Predictions describe model output, not a judgement about a "
                   "student, and confidence is not a guarantee."),
        "retention": "No uploaded rows are stored by the service; downloads are generated per request.",
    }


def report_json(report: dict) -> str:
    return json.dumps({key: value for key, value in report.items() if key != "csv"},
                      indent=2, allow_nan=False) + "\n"
