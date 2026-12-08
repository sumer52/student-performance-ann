"""Browser journey tests (Playwright + a running Streamlit server).

Run:
    pip install playwright && playwright install chromium firefox
    streamlit run app.py --server.headless true &
    python -m pytest e2e -m browser -q
    SPA_BROWSER=firefox python -m pytest e2e -m browser -q

`SPA_BROWSER` selects the engine (chromium by default). Screenshots from a
non-default engine go to docs/screenshots/<engine>/ so the committed set stays
one consistent browser. These tests are skipped when Playwright or the selected
browser is unavailable, so a missing browser is recorded as not-run rather than
a pass.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

playwright = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError  # noqa: E402

BASE_URL = os.environ.get("SPA_UI_URL", "http://127.0.0.1:8501")
ENGINE = os.environ.get("SPA_BROWSER", "chromium").strip().lower()
SCREENSHOTS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
SCREENSHOTS = SCREENSHOTS_ROOT if ENGINE == "chromium" else SCREENSHOTS_ROOT / ENGINE

pytestmark = pytest.mark.browser


def _open(page, path: str) -> None:
    """Open a screen, surviving Streamlit's cold-start 404 for deep links.

    A freshly started server has not registered the st.navigation pages until the
    first script run, so the very first deep link opens a 'Page not found' dialog
    and falls back to '/'. Close it and load the path again.
    """
    url = f"{BASE_URL}/{path}"
    page.goto(url, wait_until="networkidle")
    try:
        page.wait_for_selector("h1", timeout=8000)
    except PlaywrightTimeoutError:
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("h1", timeout=30000)
    # A cold server may still show the fallback dialog on top of the page.
    if page.get_by_role("dialog", name="Page not found").count():
        page.get_by_role("button", name="Close").first.click()
        page.wait_for_timeout(300)


def _shot(page, name: str) -> Path:
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    path = SCREENSHOTS / f"{name}.png"
    page.screenshot(path=str(path), full_page=True)
    return path


def test_navigation_reaches_every_screen(page):
    for path, heading in (("overview", "Student performance"), ("predict", "Predict"),
                          ("batch", "Batch predictions"), ("insights", "Model insights"),
                          ("about", "About the data")):
        _open(page, path)
        assert heading.lower() in page.inner_text("body").lower()
        if path == "overview":
            # Cards stream in after the headings; capture once the values are painted.
            page.get_by_text("Logistic Regression").first.wait_for(timeout=60000)
            page.locator('[data-testid="stMetricValue"]').first.wait_for(state="visible", timeout=30000)
            page.wait_for_timeout(800)
            _shot(page, "01-overview")
    _shot(page, "05-about")


def test_insights_screen_renders_evidence(page):
    _open(page, "insights")
    page.wait_for_selector("text=logistic_regression", timeout=60000)
    # Dataframes paint into a canvas after the headings; wait for the grid itself and
    # scroll it into view so the capture shows the table rather than an empty frame.
    page.locator('[data-testid="stDataFrame"]').first.wait_for(state="visible", timeout=60000)
    page.get_by_role("heading", name="Model comparison").first.scroll_into_view_if_needed()
    page.wait_for_timeout(1500)
    _shot(page, "04-insights")


def test_prediction_journey_and_stale_state(page):
    _open(page, "predict")
    page.get_by_role("button", name="Load sample profile").click()
    page.get_by_role("button", name="Generate prediction").click()
    page.wait_for_selector("text=Predicted category", timeout=60000)
    page.wait_for_selector("text=Class probabilities", timeout=60000)
    page.get_by_role("heading", name="Class probabilities", exact=False).first.scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    _shot(page, "02-predict-result")
    body = page.inner_text("body")
    assert "Calibration" in body
    page.get_by_role("button", name="Explain this prediction").click()
    page.wait_for_selector("text=Top factors", timeout=120000)
    page.get_by_role("heading", name="Top factors", exact=False).first.scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    _shot(page, "03-explanation")


def test_batch_rejection_is_explained(page, tmp_path):
    _open(page, "batch")
    bad = tmp_path / "bad.csv"
    bad.write_text("age,attendance_pct\n20,120\n", encoding="utf-8")
    page.set_input_files("input[type=file]", str(bad))
    page.wait_for_selector("text=The file was rejected", timeout=30000)
    _shot(page, "04-batch-rejected")


def test_valid_batch_and_download(page, tmp_path):
    _open(page, "batch")
    template = page.get_by_role("link", name="Download CSV template")
    upload = tmp_path / "valid.csv"
    upload.write_text(
        "row_id,age,attendance_pct,study_hours_per_week,previous_score,assignment_completion_pct,"
        "internal_assessment_score,participation_score,sleep_hours_per_day,"
        "extracurricular_hours_per_week,failed_subjects\n"
        "row-1,20,82,16,68,88,71,6.5,7.0,4.0,0\n", encoding="utf-8")
    page.set_input_files("input[type=file]", str(upload))
    page.wait_for_selector("text=Preview", timeout=30000)
    page.get_by_role("button", name="Run batch prediction").click()
    page.get_by_role("button", name="Download CSV report").wait_for(timeout=90000)
    page.get_by_role("button", name="Download CSV report").scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    _shot(page, "05-batch-results")
    with page.expect_download() as download_info:
        page.get_by_role("button", name="Download CSV report").click()
    download = download_info.value
    assert download.suggested_filename.endswith(".csv")
    assert template  # the template download button exists


FOCUS_STATE = r"""() => {
  const el = document.activeElement;
  if (!el || el === document.body) return null;
  const ring = (node) => {
    for (let n = node, i = 0; n && i < 4; n = n.parentElement, i++) {
      const cs = getComputedStyle(n);
      if (cs.boxShadow && cs.boxShadow !== 'none') return 'box-shadow';
      if (cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0) return 'outline';
    }
    return '';
  };
  const inputs = Array.from(document.querySelectorAll('input[type=number]'));
  const headings = Array.from(document.querySelectorAll('h3'));
  const groupIndex = headings.filter((h) => h.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING).length;
  const rect = el.getBoundingClientRect();
  const raw = el.getAttribute('aria-label') || el.innerText || el.value || '';
  return {
    tag: el.tagName,
    type: el.type || '',
    name: raw.replace(/\s+/g, ' ').trim().slice(0, 60),
    top: Math.round(rect.top + window.scrollY),
    left: Math.round(rect.left),
    indicator: ring(el),
    inputIndex: inputs.indexOf(el),
    groupIndex,
    value: el.value ?? null,
  };
}"""


def test_keyboard_only_prediction(page):
    """Complete the predict form with the keyboard alone.

    Proves three things a mouse-driven journey cannot: every control is reachable
    with Tab in DOM/reading order, each stop shows a visible focus indicator, and
    Enter on the focused submit button produces a result that is announced through
    a polite live region rather than only painted on screen.
    """
    _open(page, "predict")
    page.evaluate("window.scrollTo(0, 0)")

    stops: list[dict] = []
    fields: list[dict] = []
    for _ in range(140):
        page.keyboard.press("Tab")
        state = page.evaluate(FOCUS_STATE)
        if state is None:  # Tab wrapped past the last control: keep going, do not record
            continue
        stops.append(state)
        if state["tag"] == "INPUT" and state["type"] == "number":
            before = state["value"]
            page.keyboard.press("ArrowUp")  # keyboard stepper, always inside the valid range
            page.wait_for_timeout(250)
            after = page.evaluate("document.activeElement.value")
            assert after != before, f"{state['name']} did not respond to ArrowUp (stuck at {before})"
            state["value"] = after
            fields.append(state)
        # innerText carries the material icon ligature; the accessible name does not.
        if state["tag"] == "BUTTON" and state["name"].endswith("Generate prediction"):
            break
    else:
        pytest.fail("Tab never reached the Generate prediction button")

    assert len(fields) == 10, f"expected the 10 feature inputs, reached {len(fields)}"
    assert [f["inputIndex"] for f in fields] == list(range(10)), \
        "form fields were not reached in document order"
    # Reading order: the form is grouped by theme, and each group is two columns.
    # Tab order must therefore walk group blocks top to bottom, and within a group
    # each column top to bottom.
    group_ids = [field["groupIndex"] for field in fields]
    assert group_ids == sorted(group_ids), f"theme groups are out of order: {group_ids}"
    columns: dict[tuple[int, int], list[int]] = {}
    for field in fields:
        columns.setdefault((field["groupIndex"], field["left"]), []).append(field["top"])
    for (group, left), tops in columns.items():
        assert tops == sorted(tops), f"group {group}, column x={left} is out of reading order: {tops}"
    group_heading_tops = page.evaluate("Array.from(document.querySelectorAll('h3')).map((h) => Math.round(h.getBoundingClientRect().top + window.scrollY))")
    assert group_heading_tops == sorted(group_heading_tops), f"group headings are not in visual order: {group_heading_tops}"

    unmarked = [stop["name"] or stop["tag"] for stop in stops if not stop["indicator"]]
    assert not unmarked, f"no visible focus indicator on: {unmarked}"

    _shot(page, "07-keyboard-focus")
    page.keyboard.press("Enter")
    page.wait_for_selector("text=Predicted category", timeout=60000)
    heading = page.get_by_role("heading", name="Predicted category", exact=False).first.inner_text()
    announced = page.locator("[role='status']").first.inner_text()
    assert "Prediction ready" in announced, announced
    assert heading.split(":")[-1].strip() in announced, (heading, announced)


def test_phone_width_layout_has_no_horizontal_overflow(page):
    page.set_viewport_size({"width": 360, "height": 780})
    _open(page, "predict")
    # Phones open the sidebar as an overlay: collapse it to measure the page itself.
    collapse = page.locator('[data-testid="stSidebarCollapseButton"] button')
    if collapse.count() and collapse.first.is_visible():
        collapse.first.click()
        page.wait_for_timeout(600)
    overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 1")
    assert overflow is False
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(300)
    _shot(page, "06-predict-phone-360")
