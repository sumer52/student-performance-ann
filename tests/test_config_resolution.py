"""Profiles must resolve outside a checkout, and the shipped copies must not drift."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from student_performance.config import BUNDLED_CONFIG_DIR, ConfigError, load_config

REPO_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["full.yaml", "smoke.yaml"])
def test_bundled_profile_matches_repository_profile(name: str) -> None:
    assert (BUNDLED_CONFIG_DIR / name).read_bytes() == (REPO_CONFIGS / name).read_bytes(), (
        f"student_performance/configs/{name} drifted from configs/{name}; "
        "copy the repository profile into the package before building a wheel"
    )


def test_default_profile_falls_back_to_the_bundled_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SPA_PROFILE", raising=False)
    config = load_config()
    assert config.profile == "full"
    assert config.source == (BUNDLED_CONFIG_DIR / "full.yaml").resolve()
    # Paths anchor at the working directory, never at the installed package.
    assert config.path("data") == tmp_path / "data" / "student_data.csv"
    assert config.path("artifacts") == tmp_path / "models"
    assert config.path("reports") == tmp_path / "reports"


def test_working_directory_configs_take_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shutil.copytree(REPO_CONFIGS, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)
    config = load_config(profile="smoke")
    assert config.source == (tmp_path / "configs" / "smoke.yaml").resolve()
    assert config.profile == "smoke"
    assert config.get("cv.folds") == 3
    assert config.path("reports") == tmp_path / "reports"


def test_explicit_profile_anchors_at_its_own_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    profile = tmp_path / "elsewhere" / "custom.yaml"
    profile.parent.mkdir()
    profile.write_text((REPO_CONFIGS / "full.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    config = load_config(profile)
    assert config.source == profile.resolve()
    assert config.path("data") == profile.parent / "data" / "student_data.csv"


def test_unknown_profile_names_the_paths_it_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="profile 'nope'"):
        load_config(profile="nope")
