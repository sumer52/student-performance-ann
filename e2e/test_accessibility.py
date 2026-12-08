"""axe-core accessibility audit of the running Streamlit app.

axe-core 4.10.2 is vendored in `e2e/vendor/axe.min.js` (MPL-2.0, see
`e2e/vendor/axe-core.LICENSE`) so the audit runs offline and pins the rule set
it was written against. Each screen is audited after its content has painted,
against the WCAG 2.0/2.1/2.2 A and AA rule tags.

Findings are written to `docs/accessibility_audit.json` (Chromium) or
`docs/accessibility_audit-<engine>.json` (any other engine). The test fails on
any violation of serious or critical impact, and the report keeps every impact
level so a moderate finding cannot disappear silently.

Run:
    python -m pytest e2e/test_accessibility.py -m browser -q
    SPA_BROWSER=firefox python -m pytest e2e/test_accessibility.py -m browser -q
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from test_app import BASE_URL, ENGINE, _open
from test_app import playwright  # noqa: F401  (importorskip guard, shared skip)

pytestmark = pytest.mark.browser

VENDOR = Path(__file__).resolve().parent / "vendor" / "axe.min.js"
DOCS = Path(__file__).resolve().parents[1] / "docs"
REPORT = DOCS / ("accessibility_audit.json" if ENGINE == "chromium" else f"accessibility_audit-{ENGINE}.json")
TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22a", "wcag22aa"]
FAILING_IMPACTS = {"serious", "critical"}

RESULTS: list[dict] = []


def audit(page, screen: str) -> list[dict]:
    """Run axe on the current page and record the (trimmed) result."""
    assert VENDOR.is_file(), f"vendored axe-core is missing at {VENDOR}"
    page.add_script_tag(path=str(VENDOR))
    violations = page.evaluate(
        """async (tags) => {
          const result = await axe.run(document, {runOnly: {type: 'tag', values: tags}});
          return result.violations.map((v) => ({
            id: v.id,
            impact: v.impact,
            help: v.help,
            helpUrl: v.helpUrl,
            nodes: v.nodes.slice(0, 6).map((n) => ({
              target: n.target.join(' '),
              html: (n.html || '').slice(0, 180),
              failure: n.failureSummary,
            })),
            nodeCount: v.nodes.length,
          }));
        }""",
        TAGS,
    )
    RESULTS.append({"screen": screen, "url": page.url, "violations": violations})
    return violations


@pytest.fixture(scope="module", autouse=True)
def write_report():
    yield
    if not RESULTS:
        return
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for screen in RESULTS:
        for violation in screen["violations"]:
            counts[violation["impact"] or "unknown"] = counts.get(violation["impact"] or "unknown", 0) + 1
    report = {
        "engine": ENGINE,
        "axe_core": "4.10.2",
        "tags": TAGS,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": BASE_URL,
        "violation_counts_by_impact": counts,
        "screens": RESULTS,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def _assert_clean(screen: str, violations: list[dict]) -> None:
    blocking = [v for v in violations if v["impact"] in FAILING_IMPACTS]
    if blocking:
        lines = [f"{screen}: {len(blocking)} blocking axe violation(s)"]
        for violation in blocking:
            lines.append(f"  [{violation['impact']}] {violation['id']}: {violation['help']}")
            for node in violation["nodes"][:3]:
                lines.append(f"    {node['target']}\n      {node['html']}")
        pytest.fail("\n".join(lines))


def test_overview_is_accessible(page):
    _open(page, "overview")
    page.get_by_text("Logistic Regression").first.wait_for(timeout=60000)
    _assert_clean("overview", audit(page, "overview"))


def test_predict_form_is_accessible(page):
    _open(page, "predict")
    page.get_by_role("button", name="Load sample profile").wait_for(timeout=30000)
    _assert_clean("predict-form", audit(page, "predict-form"))


def test_prediction_result_and_explanation_are_accessible(page):
    _open(page, "predict")
    page.get_by_role("button", name="Load sample profile").click()
    page.get_by_role("button", name="Generate prediction").click()
    page.wait_for_selector("text=Class probabilities", timeout=60000)
    _assert_clean("predict-result", audit(page, "predict-result"))
    page.get_by_role("button", name="Explain this prediction").click()
    page.wait_for_selector("text=Top factors", timeout=120000)
    page.wait_for_timeout(500)
    _assert_clean("predict-explanation", audit(page, "predict-explanation"))


def test_insights_is_accessible(page):
    _open(page, "insights")
    page.wait_for_selector("text=logistic_regression", timeout=60000)
    page.locator('[data-testid="stDataFrame"]').first.wait_for(state="visible", timeout=60000)
    page.wait_for_timeout(1200)
    _assert_clean("insights", audit(page, "insights"))


def test_about_is_accessible(page):
    _open(page, "about")
    page.get_by_role("heading", name="About the data").wait_for(timeout=30000)
    _assert_clean("about", audit(page, "about"))
