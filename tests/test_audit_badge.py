"""The README accessibility badge must be derived from, and stay in step with, the audit."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from student_performance.accessibility import (
    BADGE,
    CLEAN_COLOUR,
    DOCS,
    FAILING_COLOUR,
    badge_problems,
    collect,
    svg,
)


def _report(violations_per_screen: dict[str, int]) -> dict:
    return {
        "screens": [
            {
                "screen": screen,
                "url": f"http://127.0.0.1/{screen}",
                "violations": [{"id": f"rule-{index}"} for index in range(count)],
            }
            for screen, count in violations_per_screen.items()
        ]
    }


def _write(directory: Path, name: str, payload: dict) -> None:
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def test_badge_counts_the_worst_engine_and_the_audited_states(tmp_path):
    _write(tmp_path, "accessibility_audit.json", _report({"overview": 0, "insights": 0}))
    _write(tmp_path, "accessibility_audit-firefox.json", _report({"overview": 2, "about": 0}))

    badge = collect(tmp_path)

    # Two findings in one engine are reported, not averaged away; states are unioned.
    assert badge["message"] == "2 violations / 3 states"
    assert badge["colour"] == FAILING_COLOUR
    assert "axe-core" in badge["label"]


def test_badge_is_clean_only_when_every_engine_is_clean(tmp_path):
    _write(tmp_path, "accessibility_audit.json", _report({"overview": 0, "predict-form": 0}))

    badge = collect(tmp_path)

    assert badge["message"] == "0 violations / 2 states"
    assert badge["colour"] == CLEAN_COLOUR


def test_badge_without_reports_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect(tmp_path)


def test_svg_carries_the_audit_text_and_colour(tmp_path):
    _write(tmp_path, "accessibility_audit.json", _report({"overview": 0}))

    markup = svg(collect(tmp_path))

    assert markup.startswith("<svg")
    assert "axe-core" in markup and "0 violations / 1 state" in markup
    assert CLEAN_COLOUR in markup
    assert 'role="img"' in markup and "<title>" in markup


def test_committed_badge_matches_the_committed_reports():
    if not (DOCS / BADGE).is_file():
        pytest.skip("no committed badge yet")
    problems = badge_problems(DOCS)
    assert not problems, "README badge is stale; run scripts/build_audit_badge.py:\n" + "\n".join(problems)
