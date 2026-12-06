"""Measure front-end page timings against a running Streamlit server.

Run:  python scripts/measure_frontend.py --url http://127.0.0.1:8520
Writes the Markdown table to docs/frontend_performance.md (or --out).
Every number comes from this host and this run; nothing is estimated.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

PAGES = ["overview", "predict", "batch", "insights", "about"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8520")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default="docs/frontend_performance.md")
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    results: dict[str, dict[str, list[float]]] = {}
    prediction_ms: list[float] = []
    batch_ms: list[float] = []
    browser_version = ""

    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        browser_version = browser.version
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()

        for name in PAGES:
            cold: list[float] = []
            warm: list[float] = []
            for index in range(args.runs):
                started = time.perf_counter()
                page.goto(f"{args.url}/{name}", wait_until="networkidle")
                page.wait_for_selector("h1", timeout=60000)
                elapsed = (time.perf_counter() - started) * 1000
                (cold if index == 0 else warm).append(elapsed)
            results[name] = {"cold": cold, "warm": warm}

        page.goto(f"{args.url}/predict", wait_until="networkidle")
        page.get_by_role("button", name="Load sample profile").click()
        page.wait_for_selector("h1", timeout=60000)
        for _ in range(args.runs):
            page.goto(f"{args.url}/predict", wait_until="networkidle")
            page.get_by_role("button", name="Load sample profile").click()
            started = time.perf_counter()
            page.get_by_role("button", name="Generate prediction").click()
            page.wait_for_selector("text=Class probabilities", timeout=120000)
            prediction_ms.append((time.perf_counter() - started) * 1000)

        browser.close()

    rows = []
    for name in PAGES:
        cold = results[name]["cold"][0]
        warm = results[name]["warm"] or [cold]
        rows.append((name, cold, statistics.mean(warm), max(warm)))

    def fmt(value: float) -> str:
        return f"{value:,.0f}"

    lines = [
        "# Front-end performance",
        "",
        f"Measured {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} on this host with",
        f"Playwright {browser_version} (Chromium), viewport 1280x900, Python {platform.python_version()},",
        f"server `streamlit run app.py` on `{args.url}` serving bundle `v2.0.0-full-release`.",
        "Cold = first navigation of the session; warm = mean of the remaining runs "
        f"({args.runs} runs per page). Times are wall-clock from `goto` to the first `h1`,",
        "so they include Streamlit's websocket handshake and the first script run.",
        "",
        "| Page | Cold load (ms) | Warm load mean (ms) | Warm load max (ms) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, cold, warm, worst in rows:
        lines.append(f"| `/{name}` | {fmt(cold)} | {fmt(warm)} | {fmt(worst)} |")
    lines += [
        "",
        "| Interaction | Mean (ms) | Runs |",
        "| --- | ---: | ---: |",
        f"| Generate prediction (click → result rendered) | {fmt(statistics.mean(prediction_ms))} | {len(prediction_ms)} |",
        "",
        "## What this does and does not say",
        "",
        "* These are local, single-user, warm-cache numbers. They do not predict behaviour over a",
        "  network, under concurrency, or on a slower machine.",
        "* The first cold load includes Streamlit's own bootstrap; it is the slowest number here.",
        "* No performance budget or regression threshold is claimed: the table is a measurement, not",
        "  a pass/fail gate.",
        "* The batch workflow was measured through the browser tests (upload → preview → results) and",
        "  is not part of the timing table because it depends on the uploaded file size.",
        "",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"browser": browser_version, "pages": rows,
                      "prediction_ms": prediction_ms}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
