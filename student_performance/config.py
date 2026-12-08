"""Configuration loading, path resolution and safe structured logging."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent
CONFIG_DIR = REPO_ROOT / "configs"
# Copies shipped inside the wheel so `pip install` has defaults without a checkout.
BUNDLED_CONFIG_DIR = PACKAGE_DIR / "configs"

_ALLOWED_PROFILES = {"smoke", "full"}


class ConfigError(ValueError):
    """Raised when a configuration file is missing or internally inconsistent."""


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path, _seen: set[Path] | None = None) -> dict:
    seen = _seen if _seen is not None else set()
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"cyclic 'extends' chain at {path}")
    seen.add(path)
    if not path.exists():
        raise ConfigError(f"configuration file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    if not isinstance(loaded, dict):
        raise ConfigError(f"configuration root must be a mapping: {path}")
    parent = loaded.pop("extends", None)
    if parent:
        parent_path = (path.parent / parent).resolve()
        loaded = _deep_merge(_read_yaml(parent_path, seen), loaded)
    return loaded


@dataclass
class Config:
    """Resolved configuration with absolute, validated paths."""

    raw: dict
    source: Path
    profile: str
    seed: int
    seeds: list[int]
    paths: dict[str, Path]

    @property
    def hash(self) -> str:
        payload = json.dumps(self.raw, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, name: str) -> Path:
        return self.paths[name]

    @property
    def as_dict(self) -> dict:
        return {
            "source": self.source.name,
            "profile": self.profile,
            "seed": self.seed,
            "seeds": self.seeds,
            "hash": self.hash,
            "paths": {k: str(v) for k, v in self.paths.items()},
            "raw": self.raw,
        }


def project_root() -> Path:
    """Directory holding repository-level assets (``docs/``, ``data/``, ``models/``).

    A source checkout is recognised by its upgrade ledger, in the current directory
    first and then above the package; anything else is treated as the caller's own
    project folder, so an installed build never points inside ``site-packages``.
    """
    ledger = Path("docs") / "upgrade_status.csv"
    for root in (Path.cwd(), REPO_ROOT):
        if (root / ledger).exists():
            return root
    return Path.cwd()


def _default_config(profile: str) -> Path:
    """Bundled profile, preferring a ``configs/`` copy in the working directory."""
    candidates = (Path.cwd() / "configs" / f"{profile}.yaml", BUNDLED_CONFIG_DIR / f"{profile}.yaml")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise ConfigError(f"configuration file not found for profile '{profile}' "
                      f"(looked in {', '.join(str(candidate) for candidate in candidates)})")


def _path_base(source: Path) -> Path:
    """Directory that relative ``paths`` entries resolve against.

    A profile in a ``configs/`` folder anchors at that folder's parent; a profile
    kept elsewhere anchors next to itself. The bundled copy anchors at the working
    directory, because the package directory is read-only after installation.
    """
    if PACKAGE_DIR in source.parents:
        return Path.cwd()
    parent = source.parent
    return parent.parent if parent.name == "configs" else parent


def load_config(path: str | Path | None = None, profile: str | None = None) -> Config:
    """Load a YAML profile and resolve its paths against the profile's project."""
    if path is None:
        source = _default_config(profile or os.environ.get("SPA_PROFILE", "full"))
    else:
        source = Path(path)
        if not source.is_absolute():
            local = Path.cwd() / source
            source = local if local.exists() else REPO_ROOT / source
    source = source.resolve()
    base = _path_base(source)
    raw = _read_yaml(source)
    prof = str(raw.get("profile") or profile or source.stem)
    if prof not in _ALLOWED_PROFILES:
        raise ConfigError(f"unknown profile '{prof}'; expected one of {sorted(_ALLOWED_PROFILES)}")

    seeds = [int(s) for s in raw.get("seeds", [7, 21, 42, 84, 2026])]
    if not seeds:
        raise ConfigError("'seeds' must contain at least one integer")
    seed = int(raw.get("seed", 42))

    raw_paths = raw.get("paths", {})
    required = {"data", "artifacts", "reports"}
    missing = required - set(raw_paths)
    if missing:
        raise ConfigError(f"config 'paths' is missing {sorted(missing)}")
    resolved: dict[str, Path] = {}
    for name, value in raw_paths.items():
        candidate = Path(value)
        resolved[name] = candidate if candidate.is_absolute() else (base / candidate)

    split = raw.get("split", {})
    total = float(split.get("dev", 0.7)) + float(split.get("calibration", 0.15)) + float(
        split.get("evaluation", 0.15)
    )
    if abs(total - 1.0) > 1e-9:
        raise ConfigError(f"split proportions must sum to 1.0 (got {total:.4f})")
    if str(split.get("strategy", "stratified")) not in {"stratified", "group"}:
        raise ConfigError("split.strategy must be 'stratified' or 'group'")
    folds = int(raw.get("cv", {}).get("folds", 5))
    if folds < 2:
        raise ConfigError("cv.folds must be >= 2")

    models = raw.get("models", {})
    if not models.get("families"):
        raise ConfigError("models.families must list at least one model family")
    unknown = set(models["families"]) - set(MODEL_FAMILY_ALIASES)
    if unknown:
        raise ConfigError(f"unknown model families: {sorted(unknown)}")

    return Config(raw=raw, source=source, profile=prof, seed=seed, seeds=seeds, paths=resolved)


MODEL_FAMILY_ALIASES = {
    "dummy",
    "logistic_regression",
    "random_forest",
    "xgboost",
    "lightgbm",
    "svm",
    "gradient_boosting",
    "ann",
}


def timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, allow_nan=False, default=_json_default) + "\n",
                    encoding="utf-8")
    return path


def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


class JsonFormatter(logging.Formatter):
    """One JSON object per line; never records feature values or identifiers."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": getattr(record, "event", record.getMessage()),
            "message": record.getMessage(),
        }
        for key in ("request_id", "model_version", "duration_ms", "status", "route", "stage", "run_id"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else "Exception"
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO, stream=sys.stderr) -> logging.Logger:
    logger = logging.getLogger("student_performance")
    if not any(isinstance(handler.formatter, JsonFormatter) for handler in logger.handlers):
        handler = logging.StreamHandler(stream)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def get_logger(name: str = "student_performance") -> logging.Logger:
    return logging.getLogger(name)
