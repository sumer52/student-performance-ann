"""Shared Playwright fixtures for the browser suites.

The engine comes from `SPA_BROWSER` (chromium by default). Keeping the launch
here means the journey tests and the accessibility audit drive the same browser
configuration.
"""
from __future__ import annotations

import os

import pytest

playwright = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")

ENGINE = os.environ.get("SPA_BROWSER", "chromium").strip().lower()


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
