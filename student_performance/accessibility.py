"""Derive the accessibility badge from the committed axe-core reports.

The README badge must never say more than the audit it points at, so both its text and
its colour are computed from `docs/accessibility_audit*.json` instead of being written
into a badge URL by hand. The SVG lives in the repository, so it renders on any branch
and on `main` without depending on an external badge service; `scripts/build_audit_badge.py`
writes it and `tests/test_audit_badge.py` fails when the committed copy drifts from the
reports.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parents[1] / "docs"
REPORTS = {
    "chromium": "accessibility_audit.json",
    "firefox": "accessibility_audit-firefox.json",
}
BADGE = "accessibility_badge.svg"
LABEL = "axe-core · WCAG 2.0–2.2 A/AA"
CLEAN_COLOUR = "#0E7C6B"
FAILING_COLOUR = "#B91C1C"


def collect(docs: Path = DOCS) -> dict:
    """Return the badge facts for the reports found in `docs`."""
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

    found = len(states)
    return {
        "label": LABEL,
        "message": f"{worst} violation{'' if worst == 1 else 's'} / {found} state{'' if found == 1 else 's'}",
        "colour": CLEAN_COLOUR if worst == 0 else FAILING_COLOUR,
        "engines": engines,
        "violations": worst,
        "states": sorted(states),
    }


def _width(text: str) -> int:
    """Approximate the flat-badge text width at 11 px without shipping a font metric."""
    return int(len(text) * 6.2) + 12


def svg(badge: dict) -> str:
    """A flat two-cell badge; the text is what the audit reports, nothing more."""
    label, message, colour = badge["label"], badge["message"], badge["colour"]
    label_w, message_w = _width(label), _width(message)
    total = label_w + message_w
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="20" '
        f'role="img" aria-label="{escape(label)}: {escape(message)}">\n'
        f"  <title>{escape(label)}: {escape(message)}</title>\n"
        f'  <linearGradient id="s" x2="0" y2="100%">'
        f'<stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
        f'<stop offset="1" stop-opacity=".1"/></linearGradient>\n'
        f'  <rect width="{total}" height="20" rx="3" fill="#3A3F44"/>\n'
        f'  <rect x="{label_w}" width="{message_w}" height="20" rx="3" fill="{colour}"/>\n'
        f'  <rect width="{total}" height="20" rx="3" fill="url(#s)"/>\n'
        f'  <g fill="#fff" text-anchor="middle" '
        f'font-family="Verdana,DejaVu Sans,sans-serif" font-size="11">\n'
        f'    <text x="{label_w / 2:.1f}" y="14">{escape(label)}</text>\n'
        f'    <text x="{label_w + message_w / 2:.1f}" y="14">{escape(message)}</text>\n'
        f"  </g>\n</svg>\n"
    )


def badge_problems(docs: Path = DOCS) -> list[str]:
    """Describe how the committed badge disagrees with the reports (empty when in sync)."""
    path = docs / BADGE
    if not path.is_file():
        return [f"{path.name} is missing; run scripts/build_audit_badge.py"]
    committed = path.read_text(encoding="utf-8")
    expected = collect(docs)
    problems = []
    for fragment in (escape(expected["label"]), escape(expected["message"]), expected["colour"]):
        if fragment not in committed:
            problems.append(f"badge does not contain {fragment!r}")
    return problems
