import numpy as np

from student_performance import splits
from student_performance.features import engineer_frame, feature_list
from student_performance.schema import LABELS, TARGET


def _manifest(frame):
    engineered = engineer_frame(frame.reset_index(drop=True))
    return splits.build_split_manifest(engineered, feature_list(True), 42, 0.15, 0.15, 5, "stratified")


def test_manifest_accounts_for_every_row(dataset):
    frame = dataset.head(900)
    manifest, meta = _manifest(frame)
    assert len(manifest) == len(frame)
    assert set(manifest["partition"]) == {"dev", "calibration", "evaluation"}
    assert sum(meta["partition_counts"].values()) == len(frame)
    assert manifest["row_index"].is_unique
    assert (manifest[manifest["partition"] == "dev"]["fold"] >= 0).all()
    assert (manifest[manifest["partition"] != "dev"]["fold"] == -1).all()


def test_partitions_are_disjoint_and_hold_out_enough(dataset):
    manifest, meta = _manifest(dataset.head(1200))
    for partition in LABELS:
        counts = meta["partition_class_counts"]
        for split_name in ("dev", "calibration", "evaluation"):
            assert counts[split_name][partition] > 0
    coverage = manifest.groupby("row_index").size()
    assert (coverage == 1).all()


def test_manifest_is_deterministic(dataset):
    frame = dataset.head(500)
    first, first_meta = _manifest(frame)
    second, second_meta = _manifest(frame)
    assert first_meta["manifest_sha256"] == second_meta["manifest_sha256"]
    assert first["partition"].tolist() == second["partition"].tolist()


def test_fold_indices_are_disjoint_and_cover_dev(dataset):
    manifest, _ = _manifest(dataset.head(700))
    folds = splits.fold_indices(manifest)
    dev_rows = int((manifest["partition"] == "dev").sum())
    seen = []
    for train_idx, valid_idx in folds:
        assert np.intersect1d(train_idx, valid_idx).size == 0
        seen.extend(valid_idx.tolist())
    assert len(seen) == dev_rows
    assert len(set(seen)) == dev_rows


def test_subsets_preserve_row_identity(dataset):
    frame = dataset.head(600).reset_index(drop=True)
    engineered = engineer_frame(frame)
    manifest, _ = _manifest(frame)
    parts = splits.subsets(engineered, manifest)
    total = sum(len(parts[name]) for name in ("dev", "calibration", "evaluation"))
    assert total == len(frame)
    assert parts["dev"][TARGET].isin(LABELS).all()
