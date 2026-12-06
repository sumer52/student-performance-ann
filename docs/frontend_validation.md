# Frontend validation

What was run, on which browser, and what was not run. Numbers and screenshots come from this
working copy; nothing here was written from memory.

## Environment

| Item | Value |
| --- | --- |
| Date | 2026-12-06 |
| Host | Windows 11 (AMD64), Python 3.13.7 |
| Server | `streamlit run app.py --server.headless true --server.port 8520` (loopback) |
| Bundle served | `v2.0.0-full-release` (verified, calibrated `temperature`) |
| Browsers | Chromium 140.0.7339.16 and Firefox 141.0 (Playwright 1.55.0), viewport 1280x900, phone pass at 360x780 |
| Test file | `e2e/test_app.py` (marker `browser`) |

## Journeys executed

Commands:

```bash
SPA_UI_URL=http://127.0.0.1:8520 python -m pytest e2e -m browser -q              # Chromium (default)
SPA_BROWSER=firefox SPA_UI_URL=http://127.0.0.1:8520 python -m pytest e2e -m browser -q
```

Results: `6 passed in 54.11s` (Chromium) and `6 passed in 171.61s` (Firefox). The engine is
selected with `SPA_BROWSER`; screenshots from a non-default engine are written to
`docs/screenshots/<engine>/`, so the committed set stays one consistent browser.

| Test | What it proves |
| --- | --- |
| `test_navigation_reaches_every_screen` | All five routes (`/overview`, `/predict`, `/batch`, `/insights`, `/about`) render and show their heading; screenshots `01-overview`, `05-about` |
| `test_insights_screen_renders_evidence` | The insights screen shows the champion family and evidence tables; screenshot `04-insights` |
| `test_prediction_journey_and_stale_state` | Load sample → generate → result with probabilities → explanation; screenshots `02-predict-result`, `03-explanation` |
| `test_batch_rejection_is_explained` | A CSV missing required columns is rejected with a message and nothing is scored; screenshot `04-batch-rejected` |
| `test_valid_batch_and_download` | A valid CSV is validated, scored, and the CSV report downloads with a `.csv` filename; screenshot `05-batch-results` |
| `test_phone_width_layout_has_no_horizontal_overflow` | At 360 px wide the predict page does not scroll horizontally; screenshot `06-predict-phone-360` |

## Screenshots in this repository

All captured by the tests above (full-page, Chromium), stored in `docs/screenshots/`. The same
journeys were then re-run on Firefox and wrote their captures to `docs/screenshots/firefox/`.

| File | Screen and state |
| --- | --- |
| `01-overview.png` | Overview with champion, CV and frozen-evaluation numbers |
| `02-predict-result.png` | Prediction result: category, confidence, entropy, status, probability table |
| `03-explanation.png` | Explanation panel with ranked factors and the association caveat |
| `04-insights.png` | Model comparison and evidence tables |
| `04-batch-rejected.png` | Upload rejected: missing required columns, nothing processed |
| `05-batch-results.png` | Batch results table, report scope and download buttons |
| `05-about.png` | About / Data screen with provenance and responsible-use limits |
| `06-predict-phone-360.png` | Predict page at 360 px width |

## Defects found and fixed during this validation

* **Deep links to the default page failed.** With `Predict` declared as the default page,
  Streamlit served it only at `/` and answered `/predict` with "Page not found". `Overview` is
  now the default page, so `/predict`, `/batch`, `/insights` and `/about` all resolve. `DESIGN.md`
  was updated to match.
* **Batch upload lost the file on rerun.** `st.file_uploader` without a key was recreated with
  an empty value, so the rejection message never appeared. The uploader now uses
  `key="batch_upload"`; the browser test asserts the specific rejection sentence instead of the
  word "rejected" that also appears in the help text.

## Cross-engine result

Firefox 141.0 was installed with `python -m playwright install firefox` and run against the same
running server, model bundle and test file; nothing in the application changed between runs.

| Journey | Chromium | Firefox |
| --- | --- | --- |
| `test_navigation_reaches_every_screen` | pass | pass |
| `test_insights_screen_renders_evidence` | pass | pass |
| `test_prediction_journey_and_stale_state` | pass | pass |
| `test_batch_rejection_is_explained` | pass | pass |
| `test_valid_batch_and_download` | pass | pass |
| `test_phone_width_layout_has_no_horizontal_overflow` | pass | pass |
| Whole run | 6 passed in 54.11s | 6 passed in 171.61s |

What the Firefox run establishes: the same labels, headings and download names resolve, the
rejection message and result tables render, the batch CSV download still produces a `.csv` file, and
the 360 px layout has no horizontal overflow — i.e. the journeys do not depend on Chromium specifics
such as its file-input implementation or its network-idle timing.

The Firefox run is about three times slower on this host (171.61 s vs 54.11 s), almost all of it in
streamlit's initial script run and the chart iframes. That is a wall-clock observation from one run
per engine, not a benchmark. Screenshots were inspected side by side: content, numbers and layout
match, with only font rasterisation differing (Firefox captures are ~10–20 KB larger). No visual
regression was found, and none is claimed to have been ruled out beyond these eight screens.

## Measured timings

See `docs/frontend_performance.md` for the measured cold/warm page loads and the
click-to-result time, including the caveats that apply to local single-user measurements.

## Not run

* **Third engine.** WebKit (Safari) was not installed or run, so behaviour there is unverified.
* **Automated accessibility audit.** No axe (or equivalent) scan and no screen-reader session was
  performed. What exists instead: semantic headings on every screen, labelled inputs (Streamlit
  `label` + help text), text alternatives for charts, contrast tokens defined in `DESIGN.md`, and
  a phone-width overflow check. That is design-level evidence, not a conformance test.
* **Keyboard-only walkthrough** beyond what the tests do (they click and type, they do not tab
  through every control).
* **Load or concurrency testing.** The UI is a single-user demonstration.
