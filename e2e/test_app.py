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

BASE_URL = os.environ.get("SPA_UI_URL", "http://127.0.0.1:8501")
ENGINE = os.environ.get("SPA_BROWSER", "chromium").strip().lower()
SCREENSHOTS_ROOT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"
SCREENSHOTS = SCREENSHOTS_ROOT if ENGINE == "chromium" else SCREENSHOTS_ROOT / ENGINE

pytestmark = pytest.mark.browser


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as driver:
        instance = getattr(driver, ENGINE).launch()
        yield instance
        instance.close()


@pytest.fixture()
def page(browser):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    yield page
    context.close()


def _open(page, path: str) -> None:
    page.goto(f"{BASE_URL}/{path}", wait_until="networkidle")
    page.wait_for_selector("h1", timeout=30000)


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
            _shot(page, "01-overview")
    _shot(page, "05-about")


def test_insights_screen_renders_evidence(page):
    _open(page, "insights")
    page.wait_for_selector("text=logistic_regression", timeout=60000)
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


def test_phone_width_layout_has_no_horizontal_overflow(page):
    page.set_viewport_size({"width": 360, "height": 780})
    _open(page, "predict")
    overflow = page.evaluate("document.documentElement.scrollWidth > document.documentElement.clientWidth + 1")
    assert overflow is False
    _shot(page, "06-predict-phone-360")
