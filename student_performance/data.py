"""Dataset loading, validation, quality audits and training-fitted reference profiles.

Raw data is never rewritten: every audit returns a report, and every fitted
statistic (imputation, outlier thresholds, reference bins) is produced from
training rows only and persisted with the model bundle.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from .schema import (
    FEATURE_NAMES,
    ID_COLUMN,
    LABELS,
    SCHEMA_VERSION,
    TARGET,
    Issue,
    assert_feature_allowlist,
    validate_feature_mapping,
)

MINORITY_WARNING = 200  # below this a 5-fold stratified split has thin class support


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_row(values: list[Any]) -> str:
    payload = "|".join(f"{value:.10g}" if isinstance(value, float) else str(value) for value in values)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def load_dataset(path: Path) -> tuple[pd.DataFrame, str]:
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path}")
    frame = pd.read_csv(path)
    # pandas parses leading-zero identifiers as integers when possible; keep the raw text
    # only for hashing and reporting, never as a model input.
    if ID_COLUMN in frame.columns:
        frame[ID_COLUMN] = frame[ID_COLUMN].astype(str)
    return frame, sha256_file(path)


def validate_dataset(frame: pd.DataFrame) -> dict:
    """Structural validation. Returns a machine-readable report; never raises for bad data."""
    errors: list[Issue] = []
    warnings: list[str] = []
    rows = int(len(frame))
    if rows == 0:
        errors.append(Issue("empty_dataset", "*", "dataset contains no rows"))
    missing_columns = [name for name in FEATURE_NAMES if name not in frame.columns]
    if missing_columns:
        errors.append(Issue("missing_columns", ",".join(missing_columns),
                            "required columns are missing: " + ", ".join(missing_columns)))
    if TARGET not in frame.columns:
        errors.append(Issue("missing_target", TARGET, "target column is missing"))
    if ID_COLUMN not in frame.columns:
        warnings.append("no identifier column; split manifests will use row hashes only")

    if TARGET in frame.columns:
        target_values = frame[TARGET]
        nulls = int(target_values.isna().sum())
        if nulls:
            errors.append(Issue("missing_labels", TARGET, f"{nulls} rows have no target label"))
        unexpected = sorted(set(target_values.dropna().astype(str)) - set(LABELS))
        if unexpected:
            errors.append(Issue("unknown_labels", TARGET, f"unexpected labels: {unexpected}"))

    available = [name for name in FEATURE_NAMES if name in frame.columns]
    non_numeric = [name for name in available if not pd.api.types.is_numeric_dtype(frame[name])]
    if non_numeric:
        errors.append(Issue("non_numeric_column", ",".join(non_numeric),
                            "features must be numeric: " + ", ".join(non_numeric)))
    non_numeric = [name for name in non_numeric if name in frame.columns]
    for name in [n for n in available if n not in non_numeric]:
        series = frame[name]
        infinite = int(np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).sum())
        if infinite:
            errors.append(Issue("non_finite_values", name, f"{infinite} infinite values in {name}"))
        from .schema import BY_NAME
        spec = BY_NAME[name]
        out_of_domain = series.notna() & ((series < spec.minimum) | (series > spec.maximum))
        if int(out_of_domain.sum()):
            errors.append(Issue("domain_violation", name,
                                f"{int(out_of_domain.sum())} values outside domain "
                                f"[{spec.minimum:g}, {spec.maximum:g}] {spec.unit}"))
        elif spec.integer:
            fractional = series.notna() & (series % 1 != 0)
            if int(fractional.sum()):
                errors.append(Issue("not_integer", name, f"{int(fractional.sum())} non-integer values in {name}"))
    missing_counts = {name: int(frame[name].isna().sum()) for name in available}
    nullable_notes = [f"{name}: {count} missing" for name, count in missing_counts.items() if count]
    if nullable_notes:
        warnings.append("missing values present; training-fitted median imputation will apply ("
                        + ", ".join(nullable_notes) + ")")

    try:
        assert_feature_allowlist(available)
    except ValueError as exc:
        errors.append(Issue("feature_allowlist", "*", str(exc)))

    return {
        "schema_version": SCHEMA_VERSION,
        "ok": not errors,
        "rows": rows,
        "columns": int(frame.shape[1]),
        "checked_features": available,
        "missing_by_column": missing_counts,
        "errors": [issue.as_dict() for issue in errors],
        "warnings": warnings,
        "class_counts": {label: int((frame[TARGET] == label).sum()) for label in LABELS} if TARGET in frame.columns else {},
    }


def dataset_profile(frame: pd.DataFrame, features: list[str] | None = None) -> dict:
    features = features or FEATURE_NAMES
    missing = {name: int(frame[name].isna().sum()) for name in features}
    summary = {}
    for name in features:
        series = frame[name].astype(float)
        summary[name] = {
            "count": int(series.notna().sum()),
            "missing": missing[name],
            "missing_pct": round(100 * missing[name] / max(len(frame), 1), 4),
            "min": _num(series.min()),
            "p01": _num(series.quantile(0.01)),
            "q1": _num(series.quantile(0.25)),
            "median": _num(series.median()),
            "q3": _num(series.quantile(0.75)),
            "p99": _num(series.quantile(0.99)),
            "max": _num(series.max()),
            "mean": _num(series.mean()),
            "std": _num(series.std()),
            "unique": int(series.nunique(dropna=True)),
            "constant": bool(series.nunique(dropna=True) <= 1),
        }
    payload = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "column_names": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_by_column": missing,
        "duplicate_rows": int(frame.duplicated().sum()),
        "feature_summary": summary,
        "constant_features": [name for name, stats in summary.items() if stats["constant"]],
    }
    if TARGET in frame.columns:
        counts = {label: int((frame[TARGET] == label).sum()) for label in LABELS}
        payload["target_counts"] = counts
        payload["target_shares_pct"] = {label: round(100 * count / max(len(frame), 1), 4) for label, count in counts.items()}
        payload["majority_baseline_accuracy"] = round(max(counts.values()) / max(len(frame), 1), 6)
    return payload


def duplicate_audit(frame: pd.DataFrame, features: list[str] | None = None) -> dict:
    """Exact duplicates, repeated identifiers, repeated predictor vectors and label conflicts."""
    features = features or FEATURE_NAMES
    exact = int(frame.duplicated().sum())
    id_dupes = 0
    if ID_COLUMN in frame.columns:
        id_dupes = int(frame[ID_COLUMN].duplicated().sum())
    vector_key = frame[features].round(10).astype(str).agg("|".join, axis=1)
    groups = vector_key.groupby(vector_key).indices
    repeated_groups = {key: idx for key, idx in groups.items() if len(idx) > 1}
    conflicts = []
    if TARGET in frame.columns:
        for key, idx in repeated_groups.items():
            labels = frame.loc[idx, TARGET].astype(str)
            if labels.nunique() > 1:
                conflicts.append({"rows": int(len(idx)), "labels": sorted(labels.unique().tolist())})
    return {
        "exact_duplicate_rows": exact,
        "repeated_identifier_rows": id_dupes,
        "unique_identifiers": int(frame[ID_COLUMN].nunique()) if ID_COLUMN in frame.columns else None,
        "repeated_predictor_vectors": int(sum(len(idx) - 1 for idx in repeated_groups.values())),
        "predictor_vector_groups": len(repeated_groups),
        "contradictory_label_groups": len(conflicts),
        "contradictory_examples": conflicts[:10],
        "policy": "Related predictor vectors are kept in the same partition; no rows are dropped when labels agree.",
        "longitudinal_note": "No time or term column exists, so repeated vectors cannot be confirmed as valid longitudinal records.",
    }


def class_balance(frame: pd.DataFrame, partition: str = "all") -> dict:
    if TARGET not in frame.columns:
        return {"partition": partition, "counts": {}, "warnings": ["target column missing"]}
    counts = {label: int((frame[TARGET] == label).sum()) for label in LABELS}
    total = max(len(frame), 1)
    warnings = [f"class {label} has {count} rows" for label, count in counts.items() if count < MINORITY_WARNING]
    return {
        "partition": partition,
        "rows": int(len(frame)),
        "counts": counts,
        "shares": {label: round(count / total, 6) for label, count in counts.items()},
        "majority_baseline": round(max(counts.values()) / total, 6),
        "warnings": warnings,
    }


def missing_report(frame: pd.DataFrame, features: list[str] | None = None) -> dict:
    features = features or FEATURE_NAMES
    total = max(len(frame), 1)
    by_column = {}
    for name in features:
        count = int(frame[name].isna().sum())
        by_column[name] = {"missing": count, "pct": round(100 * count / total, 4)}
    return {
        "rows": int(len(frame)),
        "by_column": by_column,
        "policy": "median imputation fitted on training rows only; targets are never imputed",
        "unlabeled_policy": "rows without a target label are rejected from training under an explicit policy",
    }


def outlier_audit(train: pd.DataFrame, score_on: pd.DataFrame, features: list[str] | None = None,
                  contamination: float = 0.02, seed: int = 42) -> dict:
    """IQR fences and an IsolationForest both fitted on training rows only."""
    features = features or FEATURE_NAMES
    futures = [f for f in features if train[f].notna().all()]
    x_train = train[futures].astype(float).to_numpy()
    x_score = score_on[futures].astype(float).to_numpy()
    iqr_report = {}
    for name in futures:
        series = train[name].astype(float)
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged_train = int(((series < low) | (series > high)).sum())
        score_series = score_on[name].astype(float)
        flagged_score = int(((score_series < low) | (score_series > high)).sum())
        iqr_report[name] = {
            "q1": _num(q1), "q3": _num(q3), "iqr": _num(iqr),
            "lower_fence": _num(low), "upper_fence": _num(high),
            "flagged_train": flagged_train, "flagged_scored": flagged_score,
        }
    forest = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed, n_jobs=1)
    forest.fit(x_train)
    train_flags = forest.predict(x_train) == -1
    score_flags = forest.predict(x_score) == -1
    class_impact = {}
    if TARGET in score_on.columns:
        flagged = score_on.loc[score_flags, TARGET].value_counts().to_dict()
        class_impact = {label: int(flagged.get(label, 0)) for label in LABELS}
    return {
        "method": "flags only; no rows are removed and no evaluation examples are excluded",
        "iqr": iqr_report,
        "isolation_forest": {
            "fitted_on": "training rows only",
            "contamination": contamination,
            "flag_share_train": round(float(train_flags.mean()), 6),
            "flag_share_scored": round(float(score_flags.mean()), 6),
            "flagged_scored_rows": int(score_flags.sum()),
            "flagged_class_impact": class_impact,
        },
        "domain_invalid_values": "reported separately by validate_dataset; never merged with statistical outliers",
    }


def correlation_matrices(frame: pd.DataFrame, features: list[str] | None = None) -> dict:
    features = [name for name in (features or FEATURE_NAMES) if frame[name].nunique(dropna=True) > 1]
    pearson = frame[features].astype(float).corr(method="pearson")
    spearman = frame[features].astype(float).corr(method="spearman")
    pairs = []
    for i, first in enumerate(features):
        for second in features[i + 1:]:
            value = pearson.loc[first, second]
            if pd.notna(value) and abs(value) >= 0.5:
                pairs.append({"a": first, "b": second, "pearson": round(float(value), 4)})
    return {
        "features": features,
        "constant_features_excluded": [name for name in (features or FEATURE_NAMES)
                                       if frame[name].nunique(dropna=True) <= 1],
        "pearson": {a: {b: _num(pearson.loc[a, b]) for b in features} for a in features},
        "spearman": {a: {b: _num(spearman.loc[a, b]) for b in features} for a in features},
        "collinear_pairs": sorted(pairs, key=lambda item: -abs(item["pearson"])),
        "note": ("Classes are nominal: target correlations are not computed and no numeric order "
                 "is imposed on Low/Medium/High."),
    }


def univariate_class_signal(frame: pd.DataFrame, features: list[str] | None = None) -> list[dict]:
    """Single-feature decision-stump accuracy on training rows.

    Suspiciously high values can indicate semantic leakage, so they are surfaced
    explicitly. This is not a leakage proof in either direction.
    """
    features = features or FEATURE_NAMES
    labels = frame[TARGET].astype(str)
    base_rate = labels.value_counts(normalize=True).max()
    results = []
    for name in features:
        try:
            values = frame[name].astype(float)
        except (TypeError, ValueError):
            # A non-numeric column in the candidate list is itself a leak signal.
            results.append({"feature": name, "stump_accuracy": 1.0, "threshold": None,
                            "majority_baseline": round(float(base_rate), 4),
                            "mutual_information": None, "non_numeric": True})
            continue
        best_accuracy = 0.0
        best_threshold = None
        for quantile in np.linspace(0.05, 0.95, 19):
            threshold = float(values.quantile(quantile))
            low = labels[values <= threshold]
            high = labels[values > threshold]
            if len(low) == 0 or len(high) == 0:
                continue
            accuracy = (low.value_counts().max() + high.value_counts().max()) / len(labels)
            if accuracy > best_accuracy:
                best_accuracy, best_threshold = float(accuracy), threshold
        mutual = _mutual_information(values.to_numpy(), labels.to_numpy())
        results.append({
            "feature": name,
            "stump_accuracy": round(best_accuracy, 4),
            "threshold": best_threshold,
            "majority_baseline": round(float(base_rate), 4),
            "mutual_information": round(float(mutual), 5),
        })
    return sorted(results, key=lambda item: -item["stump_accuracy"])


def _mutual_information(values: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    quantiles = np.nanquantile(values, np.linspace(0, 1, bins + 1))
    quantiles = np.unique(quantiles)
    if len(quantiles) < 3:
        return 0.0
    binned = np.digitize(values, quantiles[1:-1])
    joint = pd.crosstab(pd.Series(binned, name="bin"), pd.Series(labels, name="label")).to_numpy(dtype=float)
    total = joint.sum()
    if total == 0:
        return 0.0
    pxy = joint / total
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pxy / (px @ py)
        contrib = np.where(pxy > 0, pxy * np.log(ratio), 0.0)
    return float(np.nansum(contrib))


def leakage_audit(frame: pd.DataFrame, features: list[str] | None = None,
                  split_manifest: dict | None = None) -> dict:
    """Static leakage review: identifiers, aliases, target copies and duplicate overlap."""
    features = features or FEATURE_NAMES
    findings = []
    if TARGET in features:
        findings.append({"severity": "critical", "finding": "target column is a model input"})
    if ID_COLUMN in features:
        findings.append({"severity": "critical", "finding": "identifier column is a model input"})
    for name in features:
        if name not in frame.columns:
            continue
        if not pd.api.types.is_numeric_dtype(frame[name]):
            findings.append({"severity": "critical",
                             "finding": f"{name} is a non-numeric column in the feature list"})
            continue
        if TARGET in frame.columns:
            encoded = frame[TARGET].map({label: i for i, label in enumerate(LABELS)})
            correlation = frame[name].astype(float).corr(encoded)
            if pd.notna(correlation) and abs(correlation) > 0.95:
                findings.append({"severity": "high",
                                 "finding": f"{name} is almost a copy of the encoded target (r={correlation:.3f})"})
    signal = univariate_class_signal(frame, features) if TARGET in frame.columns else []
    suspicious = [item for item in signal if item["stump_accuracy"] >= 0.95]
    for item in suspicious:
        findings.append({"severity": "high",
                         "finding": f"{item['feature']} alone reproduces labels at "
                                    f"{item['stump_accuracy']:.1%} (stump threshold {item['threshold']})"})
    duplicate_overlap = None
    if split_manifest:
        pairs = split_manifest.get("group_overlap", {})
        duplicate_overlap = int(pairs.get("groups_crossing_partitions", 0))
        if duplicate_overlap:
            findings.append({"severity": "critical",
                             "finding": f"{duplicate_overlap} duplicate groups cross partitions"})
    return {
        "findings": findings,
        "critical": [f for f in findings if f["severity"] == "critical"],
        "single_feature_signal": signal,
        "target_provenance": "unknown: the supplied file has no label-generation documentation",
        "prediction_time": ("retrospective classification of the current reporting period; "
                            "internal_assessment_score is same-period, so this is not early warning"),
        "duplicate_group_overlap": duplicate_overlap,
        "duplicate_groups_kept_together": split_manifest.get("policy") if split_manifest else None,
        "limitations": ["Automated checks cannot certify that semantic leakage is absent.",
                        "Labels are treated as ground truth for this assignment only."],
    }


def fit_imputer(train: pd.DataFrame, features: list[str], add_indicators: bool = False) -> dict:
    """Fit median imputation on training rows and return serialisable statistics."""
    imputer = SimpleImputer(strategy="median", add_indicator=add_indicators)
    imputer.fit(train[features].astype(float))
    statistics = {name: _num(value) for name, value in zip(features, imputer.statistics_)}
    return {"statistics": statistics, "add_indicator": add_indicators,
            "fitted_on_rows": int(len(train)), "fitted_on_rows_sha": hashlib.sha256(
                ",".join(sorted(train.index.astype(str))).encode()).hexdigest()[:16]}


def reference_profile(frame: pd.DataFrame, features: list[str] | None = None, bins: int = 10) -> dict:
    """Training reference for monitoring: fixed quantile edges and expected proportions."""
    features = features or FEATURE_NAMES
    payload = {}
    for name in features:
        series = frame[name].astype(float).dropna()
        edges = np.unique(np.nanquantile(series, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            edges = np.array([float(series.min()), float(series.max()) + 1e-9])
        counts, _ = np.histogram(series, bins=edges)
        payload[name] = {
            "edges": [float(edge) for edge in edges],
            "expected_proportions": [float(count / max(counts.sum(), 1)) for count in counts],
            "mean": _num(series.mean()),
            "std": _num(series.std()),
            "min": _num(series.min()),
            "max": _num(series.max()),
            "missing_rate": round(float(frame[name].isna().mean()), 6),
        }
    return {"rows": int(len(frame)), "bins": bins, "features": payload,
            "quantile_clip": [0.001, 0.999]}


def _num(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def study_frame(frame: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
    """The allowed model input frame: ordered features plus target, nothing else."""
    features = features or FEATURE_NAMES
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError(f"cannot build study frame; missing {missing}")
    columns = features + ([TARGET] if TARGET in frame.columns else [])
    return frame[columns].copy()
