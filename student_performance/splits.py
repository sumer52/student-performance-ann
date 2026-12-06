"""Frozen split manifest: dev / calibration / evaluation, plus development folds.

The manifest is built from row content hashes and never from outcomes, so the
partition cannot be chosen to flatter a model. Exact duplicate predictor vectors
are kept in one partition (group-disjoint) whenever the stratified row split
would have separated them.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .schema import LABELS, TARGET

PARTITIONS = ("dev", "calibration", "evaluation")


def _labels(frame: pd.DataFrame) -> pd.Series:
    return frame[TARGET].astype(str)


def _group_keys(frame: pd.DataFrame, features: Iterable[str]) -> pd.Series:
    feature_list = list(features)
    return frame[feature_list].round(8).astype(str).agg("|".join, axis=1).map(
        lambda text: hashlib.sha256(text.encode()).hexdigest()[:12]
    )


def _stratified_row_split(frame: pd.DataFrame, seed: int, calibration: float, evaluation: float) -> np.ndarray:
    labels = _labels(frame)
    index = np.arange(len(frame))
    holdout = calibration + evaluation
    dev_idx, rest_idx = train_test_split(index, test_size=holdout, random_state=seed, stratify=labels)
    rest_labels = labels.iloc[rest_idx]
    cal_share = calibration / holdout
    cal_idx, eval_idx = train_test_split(rest_idx, test_size=1 - cal_share,
                                        random_state=seed, stratify=rest_labels)
    assignment = np.empty(len(frame), dtype=object)
    assignment[dev_idx] = "dev"
    assignment[cal_idx] = "calibration"
    assignment[eval_idx] = "evaluation"
    return assignment


def _group_split(frame: pd.DataFrame, groups: pd.Series, seed: int,
                 calibration: float, evaluation: float) -> np.ndarray:
    """Deterministic greedy group assignment; balances class mass, never looks at outcomes."""
    rng = np.random.default_rng(seed)
    labels = _labels(frame).to_numpy()
    targets = {"dev": 1 - calibration - evaluation, "calibration": calibration,
               "evaluation": evaluation}
    total = len(frame)
    quotas = {partition: share * total for partition, share in targets.items()}
    assigned = {partition: 0 for partition in PARTITIONS}
    class_totals = {label: int((labels == label).sum()) for label in LABELS}
    seen = {partition: {label: 0 for label in LABELS} for partition in PARTITIONS}
    assignment = np.empty(total, dtype=object)
    grouped = frame.groupby(groups, sort=False).indices
    order = list(grouped.keys())
    rng.shuffle(order)
    for key in order:
        idx = grouped[key]
        counts = {label: int((labels[idx] == label).sum()) for label in LABELS}
        best_partition, best_score = None, None
        for partition in PARTITIONS:
            quota = max(quotas[partition], 1e-9)
            # Fill each partition towards its quota first (relative deficit), then
            # break ties by how close the class mix is to the partition's target mix.
            deficit_ratio = (quota - assigned[partition]) / quota
            projected = {label: seen[partition][label] + counts[label] for label in LABELS}
            class_deviation = sum(
                abs(projected[label] / max(quotas[partition] * targets[partition], 1e-9) - 1.0)
                for label in LABELS)
            score = (-deficit_ratio, class_deviation)
            if best_score is None or score < best_score:
                best_partition, best_score = partition, score
        assignment[idx] = best_partition
        assigned[best_partition] += len(idx)
        for label in LABELS:
            seen[best_partition][label] += counts[label]
    del class_totals
    return assignment


def build_split_manifest(frame: pd.DataFrame, features: list[str], seed: int = 42,
                         calibration: float = 0.15, evaluation: float = 0.15,
                         folds: int = 5, strategy: str = "stratified",
                         dataset_sha256: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (per-row manifest frame, manifest metadata)."""
    if strategy not in {"stratified", "group"}:
        raise ValueError("strategy must be 'stratified' or 'group'")
    groups = _group_keys(frame, features)
    assignment = None
    policy_used = "stratified row split"
    if strategy == "group":
        assignment = _group_split(frame, groups, seed, calibration, evaluation)
        policy_used = "group-disjoint greedy split"
    else:
        assignment = _stratified_row_split(frame, seed, calibration, evaluation)
        crossing = pd.DataFrame({"group": groups, "partition": assignment}).drop_duplicates()
        overlaps = int(crossing.groupby("group")["partition"].nunique().gt(1).sum())
        if overlaps:
            assignment = _group_split(frame, groups, seed, calibration, evaluation)
            policy_used = "group-disjoint greedy split (duplicate vectors present)"

    fold = np.full(len(frame), -1, dtype=int)
    dev_mask = assignment == "dev"
    dev_positions = np.flatnonzero(dev_mask)
    dev_labels = _labels(frame.iloc[dev_positions])
    min_class = int(dev_labels.value_counts().min())
    effective_folds = folds if min_class >= folds else max(2, min_class)
    if min_class < 2:
        raise ValueError(f"development partition has a class with {min_class} rows; cannot cross-validate")
    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=seed)
    for fold_id, (_, holdout_local) in enumerate(skf.split(dev_positions, dev_labels)):
        fold[dev_positions[holdout_local]] = fold_id

    row_ids = []
    if "student_id" in frame.columns:
        base = frame["student_id"].astype(str)
    else:
        base = pd.Series(np.arange(len(frame)).astype(str), index=frame.index)
    for value in base:
        row_ids.append(hashlib.sha256(value.encode()).hexdigest()[:16])

    manifest = pd.DataFrame({
        "row_index": np.arange(len(frame)),
        "row_id": row_ids,
        "partition": assignment,
        "fold": fold,
        "label": _labels(frame),
        "group": groups.to_numpy(),
    })
    _assert_disjoint(manifest, frame)
    crossing = manifest.drop_duplicates(["group", "partition"]).groupby("group")["partition"].nunique()
    partition_counts = {partition: int((manifest["partition"] == partition).sum()) for partition in PARTITIONS}
    class_counts = {
        partition: {label: int(((manifest["partition"] == partition) & (manifest["label"] == label)).sum())
                    for label in LABELS}
        for partition in PARTITIONS
    }
    metadata = {
        "dataset_sha256": dataset_sha256,
        "seed": seed,
        "strategy": strategy,
        "policy_used": policy_used,
        "proportions_requested": {"dev": 1 - calibration - evaluation, "calibration": calibration,
                                  "evaluation": evaluation},
        "folds": int(effective_folds),
        "rows": int(len(manifest)),
        "partition_counts": partition_counts,
        "partition_class_counts": class_counts,
        "group_overlap": {
            "groups": int(manifest["group"].nunique()),
            "groups_crossing_partitions": int(crossing.gt(1).sum()),
            "duplicate_rows_with_repeats": int(manifest.duplicated(["group"]).sum()),
        },
        "manifest_sha256": hashlib.sha256(
            manifest[["row_id", "partition", "fold", "label"]].to_csv(index=False).encode()).hexdigest(),
        "notes": [
            "Partitions are derived from row hashes and labels only; outcomes are never used to place rows.",
            "The historical 70/15/15 split from train.py is a named legacy benchmark, not an untouched test set.",
        ],
    }
    return manifest, metadata


def _assert_disjoint(manifest: pd.DataFrame, frame: pd.DataFrame) -> None:
    if manifest["row_index"].duplicated().any():
        raise AssertionError("split manifest contains duplicate row indexes")
    if not set(manifest["partition"]).issubset(set(PARTITIONS)):
        raise AssertionError("unknown partition label in manifest")
    if len(manifest) != len(frame):
        raise AssertionError("split manifest does not account for every row")
    dev = manifest[manifest["partition"] == "dev"]
    if (dev["fold"] < 0).any():
        raise AssertionError("development rows must all carry a fold id")
    if (manifest[manifest["partition"] != "dev"]["fold"] != -1).any():
        raise AssertionError("non-development rows must not carry a fold id")
    counts = manifest.groupby("partition").size().to_dict()
    if sum(counts.values()) != len(frame):
        raise AssertionError(f"partition accounting mismatch: {counts}")


def save_manifest(manifest: pd.DataFrame, metadata: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "split_manifest.csv.gz"
    with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as handle:
        manifest.to_csv(handle, index=False)
    (directory / "split_manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return csv_path


def load_manifest(directory: Path) -> tuple[pd.DataFrame, dict]:
    metadata = json.loads((directory / "split_manifest.json").read_text(encoding="utf-8"))
    with gzip.open(directory / "split_manifest.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        manifest = pd.read_csv(handle)
    return manifest, metadata


def subsets(frame: pd.DataFrame, manifest: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Slice the frame by the frozen manifest, preserving row order."""
    aligned = manifest.set_index("row_index").reindex(frame.index)
    if aligned["partition"].isna().any():
        raise AssertionError("manifest does not cover the supplied data")
    output = {}
    for partition in PARTITIONS:
        mask = aligned["partition"].to_numpy() == partition
        output[partition] = frame.loc[mask].reset_index(drop=True)
    output["dev_folds"] = aligned.loc[aligned["partition"] == "dev", "fold"].to_numpy()
    return output


def fold_indices(manifest: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    import warnings
    dev = manifest[manifest["partition"] == "dev"].reset_index(drop=True)
    folds = sorted(int(value) for value in dev["fold"].unique())
    if len(folds) < 2:
        raise AssertionError("development partition needs at least two folds")
    output = []
    for fold in folds:
        valid = dev.index[dev["fold"] == fold].to_numpy()
        train = dev.index[dev["fold"] != fold].to_numpy()
        if np.intersect1d(train, valid).size:
            raise AssertionError(f"fold {fold} train and validation overlap")
        output.append((train, valid))
    del warnings
    return output
