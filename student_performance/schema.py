"""Versioned feature contract shared by training, API, UI and batch paths.

Two different ideas are kept apart:
  * domain limits - values that are impossible in the phenomenon (e.g. negative
    hours, attendance above 100%); these are errors.
  * training range - values the fitted model has seen; values outside it are
    accepted but flagged as extrapolation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

SCHEMA_VERSION = "2.0.0"
TARGET = "performance_category"
ID_COLUMN = "student_id"
LABELS = ["Low", "Medium", "High"]


@dataclass(frozen=True)
class Feature:
    name: str
    unit: str
    description: str
    minimum: float
    maximum: float
    integer: bool = False
    group: str = "Academic"
    help: str = ""

    def clipped_bounds(self) -> tuple[float, float]:
        """Wide plotting/UI bounds; the true domain limits stay in `minimum`/`maximum`."""
        return self.minimum, self.maximum


FEATURES: list[Feature] = [
    Feature("age", "years", "Student age", 10, 100, integer=True, group="Context",
            help="Age in completed years."),
    Feature("attendance_pct", "% of scheduled sessions", "Attendance percentage", 0, 100,
            group="Engagement", help="Share of scheduled classes attended."),
    Feature("study_hours_per_week", "hours/week", "Self-reported study time per week", 0, 168,
            group="Engagement", help="Total study time outside class in a typical week."),
    Feature("previous_score", "score (0-100)", "Score in the previous assessment period", 0, 100,
            group="Prior attainment", help="Carried forward from the earlier assessment period."),
    Feature("assignment_completion_pct", "% of assignments", "Assignment completion", 0, 100,
            group="Engagement", help="Share of set assignments submitted."),
    Feature("internal_assessment_score", "score (0-100)", "Internal assessment score", 0, 100,
            group="Academic", help="Score on internal assessments in the same term."),
    Feature("participation_score", "score (1-10)", "Class participation score", 0, 10,
            group="Engagement", help="Instructor-rated participation on a 1-10 scale."),
    Feature("sleep_hours_per_day", "hours/day", "Average sleep per day", 0, 24,
            group="Wellbeing", help="Self-reported typical sleep per night."),
    Feature("extracurricular_hours_per_week", "hours/week", "Extracurricular activity per week", 0, 168,
            group="Wellbeing", help="Time in sport, clubs or other activities."),
    Feature("failed_subjects", "subjects", "Number of failed subjects", 0, 20, integer=True,
            group="Academic", help="Subjects failed in the current reporting period."),
]

FEATURE_NAMES = [feature.name for feature in FEATURES]
BY_NAME = {feature.name: feature for feature in FEATURES}

SIMILARITY_TERMS = ("performance", "category", "grade", "class", "label", "target", "result", "risk")


@dataclass(frozen=True)
class Issue:
    code: str
    field: str
    message: str

    def as_dict(self) -> dict:
        return {"code": self.code, "field": self.field, "message": self.message}


def validate_feature_mapping(values: dict[str, Any], *, allow_missing: bool = False) -> list[Issue]:
    """Validate one student's raw feature mapping without mutating it."""
    issues: list[Issue] = []
    if not isinstance(values, dict):
        return [Issue("not_an_object", "*", "features must be a JSON object keyed by feature name")]
    missing = [name for name in FEATURE_NAMES if name not in values]
    if missing and not allow_missing:
        issues.append(Issue("missing_features", ",".join(missing),
                            "required features are missing: " + ", ".join(missing)))
    extra = [name for name in values if name not in BY_NAME]
    if extra:
        issues.append(Issue("unknown_features", ",".join(extra),
                            "unknown features are not accepted: " + ", ".join(extra)))
    for name in FEATURE_NAMES:
        if name not in values:
            continue
        value = values[name]
        if value is None:
            issues.append(Issue("missing_value", name, f"{name} is required and may not be null"))
            continue
        if isinstance(value, bool):
            issues.append(Issue("boolean_value", name, f"{name} must be numeric, not a boolean"))
            continue
        if isinstance(value, str):
            stripped = value.strip()
            try:
                number = float(stripped)
            except ValueError:
                issues.append(Issue("non_numeric", name, f"{name} must be numeric"))
                continue
            value = number
        if not isinstance(value, (int, float)):
            issues.append(Issue("non_numeric", name, f"{name} must be numeric"))
            continue
        number = float(value)
        if not math.isfinite(number):
            issues.append(Issue("non_finite", name, f"{name} must be finite"))
            continue
        spec = BY_NAME[name]
        if number < spec.minimum or number > spec.maximum:
            issues.append(Issue("domain_violation", name,
                                f"{name} must be between {spec.minimum:g} and {spec.maximum:g} {spec.unit}"))
        elif spec.integer and float(number) != math.floor(float(number)):
            issues.append(Issue("not_integer", name, f"{name} must be a whole number"))
    return issues


def coerce_features(values: dict[str, Any]) -> dict[str, float]:
    """Return the validated, ordered numeric feature mapping (raises on invalid input)."""
    issues = validate_feature_mapping(values)
    if issues:
        raise ValueError("; ".join(issue.message for issue in issues))
    return {name: float(values[name]) for name in FEATURE_NAMES}


def schema_payload(training_bounds: dict[str, dict] | None = None) -> dict:
    features = []
    for spec in FEATURES:
        entry: dict[str, Any] = {
            "name": spec.name,
            "unit": spec.unit,
            "description": spec.description,
            "group": spec.group,
            "help": spec.help,
            "domain": {"min": spec.minimum, "max": spec.maximum, "integer": spec.integer},
        }
        if training_bounds and spec.name in training_bounds:
            entry["training_range"] = training_bounds[spec.name]
        features.append(entry)
    return {
        "schema_version": SCHEMA_VERSION,
        "target": TARGET,
        "classes": LABELS,
        "class_order_note": "Class order is fixed as Low, Medium, High everywhere; never alphabetical.",
        "features": features,
        "id_column": {"name": ID_COLUMN, "accepted": False, "note": "Identifiers are never model inputs."},
        "compatibility": "Additional or missing fields are rejected with 422; unknown fields are never ignored.",
    }


def feature_frame_columns(df_columns: Iterable[str]) -> list[str]:
    columns = list(df_columns)
    return [name for name in FEATURE_NAMES if name in columns]


def is_target_alias(column: str) -> bool:
    lowered = column.lower()
    if column in FEATURE_NAMES or column == ID_COLUMN:
        return False
    return any(term in lowered for term in SIMILARITY_TERMS)


def assert_feature_allowlist(columns: Iterable[str]) -> None:
    """Reject any feature list that smuggles in the target, an identifier or a plausible alias."""
    columns = list(columns)
    if TARGET in columns:
        raise ValueError("target column must not be a model input")
    if ID_COLUMN in columns:
        raise ValueError("identifier column must not be a model input")
    aliases = [column for column in columns if is_target_alias(column)]
    if aliases:
        raise ValueError(f"columns look like target aliases and must not be inputs: {aliases}")
