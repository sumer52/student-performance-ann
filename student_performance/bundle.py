"""Immutable model bundles, checksum verification and rollback."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .calibration import CalibratedModel
from .schema import FEATURE_NAMES, LABELS, SCHEMA_VERSION, schema_payload


class BundleError(RuntimeError):
    """A bundle is missing, incomplete, tampered with or schema-incompatible."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def dependency_versions() -> dict:
    import importlib

    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "tensorflow", "xgboost", "lightgbm",
                 "shap", "optuna", "joblib", "fastapi", "streamlit"):
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[name] = "not-installed"
    return versions


def create_bundle(directory: Path, *, model: CalibratedModel, family: str, params: dict,
                  run_id: str, dataset_sha256: str, split_manifest_sha256: str, config_hash: str,
                  training_rows: int, selection: dict, evaluation: dict, imputer: dict,
                  reference: dict, training_bounds: dict, artifacts: dict,
                  validation_tolerance: float = 1e-6) -> dict:
    """Write one immutable version directory and return its manifest."""
    directory.mkdir(parents=True, exist_ok=True)
    save_info = model.save(directory, stem="model")
    version = f"v2.0.0-{run_id}"
    # newline="\n" keeps the bytes identical on every platform: the manifest hashes
    # these files, and a checkout that rewrites CRLF would break the checksums.
    (directory / "schema.json").write_text(json.dumps(schema_payload(training_bounds), indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    (directory / "reference_profile.json").write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8",
                                                    newline="\n")
    (directory / "imputer.json").write_text(json.dumps(imputer, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "model_version": version,
        "bundle_schema": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "family": family,
        "family_label": family,
        "params": params,
        "class_order": LABELS,
        "features": FEATURE_NAMES,
        "feature_engineering": "engineered features are inside the serialised pipeline",
        "training_rows": int(training_rows),
        "dataset_sha256": dataset_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "config_hash": config_hash,
        "git_commit": git_commit(),
        "run_id": run_id,
        "selection": selection,
        "evaluation": evaluation,
        "calibration": save_info["calibrator"],
        "artifacts": save_info,
        "serving_contract": {
            "prediction_fields": ["predicted_category", "probabilities", "confidence", "model_version"],
            "class_order": LABELS,
            "validation_tolerance": validation_tolerance,
        },
        "provenance": {
            "labels": "supplied target column; generation method unknown",
            "data": "approved dataset tracked with DVC; raw file is immutable",
        },
        "dependencies": dependency_versions(),
        "notes": [
            "Only this validated bundle may be served.",
            "The manifest distinguishes the evaluated model from any later refit.",
            "Pickle/joblib artifacts are loaded only from this trusted directory.",
        ],
    }
    files = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            files[path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    manifest["files"] = files
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
                                            newline="\n")
    del artifacts
    return manifest


def verify_bundle(directory: Path) -> dict:
    """Fail loudly on tampering, missing parts or an incompatible schema."""
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise BundleError(f"bundle manifest missing in {directory}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("bundle_schema") != SCHEMA_VERSION:
        raise BundleError(f"incompatible bundle schema {manifest.get('bundle_schema')}; expected {SCHEMA_VERSION}")
    if manifest.get("class_order") != LABELS:
        raise BundleError("bundle class order does not match the contract")
    if list(manifest.get("features", [])) != FEATURE_NAMES:
        raise BundleError("bundle feature list does not match the contract")
    for name, info in manifest.get("files", {}).items():
        path = directory / name
        if not path.exists():
            raise BundleError(f"bundle file missing: {name}")
        if sha256(path) != info["sha256"]:
            raise BundleError(f"checksum mismatch for {name}; artifact may be corrupt or tampered with")
    required = ["model_base.joblib", "model_calibrator.joblib", "schema.json"]
    if manifest["artifacts"]["base_kind"] == "ann_pipeline":
        required = ["model_base.keras", "model_base.json", "model_base_prep.joblib",
                    "model_calibrator.joblib", "schema.json"]
    missing = [name for name in required if not (directory / name).exists()
               and not (name == "model_base.joblib" and manifest["artifacts"]["base_kind"] == "ann_pipeline")]
    if missing:
        raise BundleError(f"bundle incomplete; missing {missing}")
    model = CalibratedModel.load(directory, "model", manifest["artifacts"]["base_kind"])
    if list(model.classes_) != LABELS:
        raise BundleError("loaded model class order mismatch")
    return manifest


def load_bundle(directory: Path) -> tuple[CalibratedModel, dict]:
    manifest = verify_bundle(directory)
    model = CalibratedModel.load(directory, "model", manifest["artifacts"]["base_kind"])
    return model, manifest


def activate(models_root: Path, version_dir: Path) -> dict:
    manifest = verify_bundle(version_dir)
    pointer = {
        "model_version": manifest["model_version"],
        "path": version_dir.name,
        "activated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": manifest["run_id"],
    }
    (models_root / "active.json").write_text(json.dumps(pointer, indent=2) + "\n", encoding="utf-8",
                                               newline="\n")
    return pointer


def active_pointer(models_root: Path) -> dict | None:
    path = models_root / "active.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise BundleError(f"active pointer is corrupt: {exc}") from exc


def rollback(models_root: Path, version: str) -> dict:
    """Point active.json at an earlier, still-validating bundle."""
    target = models_root / version
    if not target.exists():
        raise BundleError(f"cannot roll back; version directory not found: {target}")
    manifest = verify_bundle(target)
    pointer = activate(models_root, target)
    return {"rolled_back_to": manifest["model_version"], **pointer}


def list_bundles(models_root: Path) -> list[dict]:
    output = []
    for path in sorted(models_root.glob("v2.0.0-*")):
        if not path.is_dir():
            continue
        try:
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        output.append({"version": manifest["model_version"], "family": manifest["family"],
                       "created": manifest.get("created_utc"), "path": path.name})
    return output


def environment_summary() -> dict:
    return {"dependencies": dependency_versions(), "git_commit": git_commit(),
            "note": "CPU-only execution baseline; deterministic ops enabled where supported"}
