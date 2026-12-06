"""The README accessibility badge must be derived from, and stay in step with, the audit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from student_performance.accessibility import BADGE, DOCS, badge_problems, collect


def _report(violations_per_screen: dict[str, int]) -> dict:
    return {
        "schemaVersion": 1,
        "screens": [
            {
                "screen": screen,
                "url": f"http://127.0.0.1/{screen}",
                "violations": [{"id": f"rule-{index}"} for index in range(count)],
            }
            for screen, count in violations_per_screen.items()
        ],
    }


def _write(directory: Path, name: str, payload: dict) -> None:
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def test_badge_counts_the_worst_engine_and_the_audited_states(tmp_path):
    _write(tmp_path, "accessibility_audit.json", _report({"overview": 0, "insights": 0}))
    _write(tmp_path, "accessibility_audit-firefox.json", _report({"overview": 2, "about": 0}))

    badge = collect(tmp_path)

    # Two findings in one engine are reported, not averaged away, and states are unioned.
    assert badge["message"] == "2 violations / 3 states"
    assert badge["color"] == "red"
    assert badge["label"].startswith("axe-core")


def test_badge_is_green_only_when_every_engine_is_clean(tmp_path):
    _write(tmp_path, "accessibility_audit.json", _report({"overview": 0, "predict-form": 0}))

    badge = collect(tmp_path)

    assert badge["message"] == "0 violations / 2 states"
    assert badge["color"] == "brightgreen"


def test_badge_without_reports_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect(tmp_path)


def test_committed_badge_matches_the_committed_reports():
    if not (DOCS / BADGE).is_file():
        pytest.skip("no committed badge yet")
    problems = badge_problems(DOCS)
    assert not problems, "README badge is stale; run scripts/build_audit_badge.py:\n" + "\n".join(problems)
