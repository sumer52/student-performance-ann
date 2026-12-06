"""Derive the accessibility badge from the committed axe-core reports.

The README badge must never say more than the audit it points at, so the values are
computed from `docs/accessibility_audit*.json` instead of being written into the badge
URL by hand. `scripts/build_audit_badge.py` writes the file, and
`tests/test_audit_badge.py` fails when the committed copy no longer matches the reports.
"""
from __future__ import annotations

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
REPORTS = {
    "chromium": "accessibility_audit.json",
    "firefox": "accessibility_audit-firefox.json",
}
BADGE = "accessibility_badge.json"


def collect(docs: Path = DOCS) -> dict:
    """Return the shields.io endpoint document for the reports found in `docs`."""
    engines: list[str] = []
    states: set[str] = set()
    worst = 0
    for engine, name in REPORTS.items():
        path = docs / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        engines.append(engine)
        states.update(screen["screen"] for screen in data["screens"])
        # Keep the worse engine: a finding in one browser must not be hidden by the other.
        worst = max(worst, sum(len(screen["violations"]) for screen in data["screens"]))

    if not engines:
        raise FileNotFoundError(f"no accessibility report found in {docs}")

    return {
        "schemaVersion": 1,
        "label": "axe-core · WCAG 2.0–2.2 A/AA",
        "message": f"{worst} violation{'' if worst == 1 else 's'} / {len(states)} states",
        "color": "brightgreen" if worst == 0 else "red",
    }


def badge_problems(docs: Path = DOCS) -> list[str]:
    """Describe how the committed badge disagrees with the reports (empty when in sync)."""
    path = docs / BADGE
    if not path.is_file():
        return [f"{path.name} is missing; run scripts/build_audit_badge.py"]
    committed = json.loads(path.read_text(encoding="utf-8"))
    expected = collect(docs)
    problems = [f"{key}: badge has {committed.get(key)!r}, reports say {value!r}"
                for key, value in expected.items() if committed.get(key) != value]
    extra = sorted(set(committed) - set(expected))
    if extra:
        problems.append(f"unexpected badge keys: {', '.join(extra)}")
    return problems
