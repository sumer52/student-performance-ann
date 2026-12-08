"""Write `docs/accessibility_badge.svg` from the committed axe reports.

Run after the accessibility suite so the README badge reflects the reports beside it:

    python -m pytest e2e/test_accessibility.py -m browser -q
    SPA_BROWSER=firefox python -m pytest e2e/test_accessibility.py -m browser -q
    python scripts/build_audit_badge.py

`tests/test_audit_badge.py` fails when the committed badge disagrees with the reports.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from student_performance.accessibility import BADGE, DOCS, collect, svg  # noqa: E402


def main() -> int:
    try:
        badge = collect(DOCS)
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}; run e2e/test_accessibility.py first")
    out = DOCS / BADGE
    out.write_text(svg(badge), encoding="utf-8", newline="\n")
    print(f"wrote {out}: {badge['message']} ({', '.join(badge['engines'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
