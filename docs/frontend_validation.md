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

Results after the keyboard journey: `12 passed in 78.06s` (Chromium) and `12 passed in 179.30s`
(Firefox) — 7 journeys and 5 accessibility audits per engine. The engine is selected with
`SPA_BROWSER`; screenshots from a non-default engine are written to `docs/screenshots/<engine>/`, so
the committed set stays one consistent browser.

| Test | What it proves |
| --- | --- |
| `test_navigation_reaches_every_screen` | All five routes (`/overview`, `/predict`, `/batch`, `/insights`, `/about`) render and show their heading; screenshots `01-overview`, `05-about` |
| `test_insights_screen_renders_evidence` | The insights screen shows the champion family and evidence tables; screenshot `04-insights` |
| `test_prediction_journey_and_stale_state` | Load sample → generate → result with probabilities → explanation; screenshots `02-predict-result`, `03-explanation` |
| `test_batch_rejection_is_explained` | A CSV missing required columns is rejected with a message and nothing is scored; screenshot `04-batch-rejected` |
| `test_valid_batch_and_download` | A valid CSV is validated, scored, and the CSV report downloads with a `.csv` filename; screenshot `05-batch-results` |
| `test_phone_width_layout_has_no_horizontal_overflow` | At 360 px wide the predict page does not scroll horizontally; screenshot `06-predict-phone-360` |
| `test_keyboard_only_prediction` | Tab reaches all 10 fields in reading order with a visible focus ring, ArrowUp edits each value, Enter submits, and the result is announced in a live region; screenshot `07-keyboard-focus` |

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
| `07-keyboard-focus.png` | Predict form completed with the keyboard, Generate prediction focused (ink focus ring) |

## Visual redesign pass (2026-12-07)

The interface was restyled without changing any route, widget label or result: theme tokens in
`.streamlit/config.toml`, a shared token stylesheet plus components in `student_performance/ui.py`
(hero, section headings, chips, class badge, probability meters, factor bars, sidebar brand block) and
Material Symbols icons everywhere an emoji used to be. `DESIGN.md` documents the tokens and components.

Both engines were re-run against the redesigned app on port 8523 with the results above, and every
screenshot in `docs/screenshots/` and `docs/screenshots/firefox/` was regenerated from those runs. Unit
suite: `89 passed`.

Three defects surfaced while re-running the journeys and were fixed in the same pass:

* **The model comparison table never rendered.** The sort control mapped its value to a column name
  that only existed for the default metric (`macro_f1` vs `CV macro F1`), so any sort raised a
  `KeyError` and the table stayed empty. `app.py` now maps all three sort options to their display
  columns.
* **Icons leaked into heading text.** Heading icons were written into the markdown (`### :material/
  leaderboard: Model comparison`), so the glyph name became part of the accessible heading text.
  Sections now use `st.header(..., icon=..., divider=True)`, which keeps the glyph `aria-hidden`.
* **Screenshots captured before the page settled.** The overview and insights captures could show empty
  metric cards or an unpainted dataframe, and the 360 px capture showed the sidebar overlay instead of
  the page. The tests now wait for the metric values / grid to paint, and collapse the phone sidebar
  before measuring horizontal overflow.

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
| `test_keyboard_only_prediction` | pass | pass |
| Accessibility audits (`test_accessibility.py`, below) | 5 pass | 5 pass |
| Whole run | 12 passed in 78.06s | 12 passed in 179.30s |

What the Firefox run establishes: the same labels, headings and download names resolve, the
rejection message and result tables render, the batch CSV download still produces a `.csv` file, and
the 360 px layout has no horizontal overflow — i.e. the journeys do not depend on Chromium specifics
such as its file-input implementation or its network-idle timing.

The Firefox run is about three times slower on this host (171.61 s vs 54.11 s), almost all of it in
streamlit's initial script run and the chart iframes. That is a wall-clock observation from one run
per engine, not a benchmark. Screenshots were inspected side by side: content, numbers and layout
match, with only font rasterisation differing (Firefox captures are ~10–20 KB larger). No visual
regression was found, and none is claimed to have been ruled out beyond these eight screens.

## Automated accessibility audit (axe-core)

axe-core 4.10.2 is vendored at `e2e/vendor/axe.min.js` (MPL-2.0, licence file beside it) and injected
into each page by `e2e/test_accessibility.py`, which audits the WCAG 2.0, 2.1 and 2.2 A/AA rule tags
(`wcag2a`, `wcag2aa`, `wcag21a`, `wcag21aa`, `wcag22a`, `wcag22aa`).

```bash
python -m pytest e2e/test_accessibility.py -m browser -q
SPA_BROWSER=firefox python -m pytest e2e/test_accessibility.py -m browser -q
```

| Audited state | Rules applied | Chromium 140 | Firefox 141 |
| --- | --- | --- | --- |
| Overview | WCAG 2.0–2.2 A/AA | 0 violations | 0 violations |
| Predict form | WCAG 2.0–2.2 A/AA | 0 violations | 0 violations |
| Prediction result | WCAG 2.0–2.2 A/AA | 0 violations | 0 violations |
| Explanation panel | WCAG 2.0–2.2 A/AA | 0 violations | 0 violations |
| Model insights | WCAG 2.0–2.2 A/AA | 0 violations | 0 violations |
| About / Data | WCAG 2.0–2.2 A/AA | 0 violations | 0 violations |

Raw output: `docs/accessibility_audit.json` (Chromium) and `docs/accessibility_audit-firefox.json`,
with axe version, rule tags, timestamp and, for any finding, its impact, target selector and failure
summary. The test fails on `serious` or `critical` impact and records lower impacts so they cannot pass
unnoticed.

The README badge is generated from those two files by `python scripts/build_audit_badge.py`, which
writes `docs/accessibility_badge.svg`: the label names the rule set, the message is the violation
count over the audited states, and the worse engine wins so one browser cannot hide the other's
findings. The SVG is committed and served from the repository, so it renders on the feature branch
and on `main` without a third-party badge service. `tests/test_audit_badge.py` fails when the
committed badge no longer matches the committed reports, so the badge cannot drift into a claim the
audit does not support.

### Findings and fixes

The first run against the redesigned interface failed with **5 violations across 4 screens**:

| Rule | Impact | Node | Cause | Fix |
| --- | --- | --- | --- | --- |
| `color-contrast` | serious | `.sp-eyebrow` (4 screens) | brand teal `#0E7C6B` on its own tint `#E6F3F0` = 3.2:1 | text darkened to `#0B5F53` (6.6:1) |
| `color-contrast` | serious | `code` inside captions (overview, insights) | Streamlit dims caption containers to `opacity: .6`, blending `#0B4F46` down to `#69938e` = 3.2:1 | captions forced to full opacity with the muted token colour, inline code set to `#0B4F46` on `#F1F5F9` (8.6:1) |
| `image-alt` | critical | six evidence figures on Model insights | `st.image(caption=...)` does not set `alt` | new `ui.figure()` renders each figure with an explicit `alt` description |

The re-run is green on both engines. The fixes are visual/structural only: the journey suite still
passes unchanged on both browsers, and the committed screenshots were regenerated afterwards.

## Keyboard-only journey

`test_keyboard_only_prediction` drives the predict form with the keyboard alone — no clicks, no
`fill()`, no mouse scroll — and asserts the whole path end to end:

* **Reachability and order.** Tab alone reaches Generate prediction; along the way all 10 feature
  inputs are focused exactly once, in document order (`inputIndex` 0–9). The form's theme groups are
  walked top to bottom and, inside each group, each column top to bottom, so focus order matches the
  visual reading order of the two-column layout rather than jumping between columns.
* **Visible focus.** Every stop is checked against a focus-indicator probe: the element or one of its
  four ancestors must have a non-`none` `box-shadow` ring or a non-zero outline. The list of stops
  covers the skip link, sidebar navigation, heading anchors, help buttons, inputs and the three action
  buttons.
* **Editing.** Each input is changed with ArrowUp (the native stepper, always inside the declared
  range) and the value must change before focus moves on; the values are then committed by Streamlit
  on blur, so the submitted form is the one the keyboard built.
* **Submission and announcement.** Enter on the focused primary button generates the prediction; the
  heading `Predicted category: …` appears and a `role="status"` / `aria-live="polite"` region carries
  the same category with its confidence, so the result is announced without moving focus.

### Defects this journey found and fixed

A probe of the focus indicator before writing the assertions showed three gaps the mouse journeys could
never reveal:

| Element | Before | Fix |
| --- | --- | --- |
| Number inputs (10) | No outline and no ring on the input or its wrapper; a keyboard user could not see which field had focus | teal outline on `input:focus-visible` plus a teal `:focus-within` ring on the number-input wrapper |
| Sidebar navigation links | Only a faint background tint on focus | 2 px teal outline with 2 px offset |
| Scrollable main region | Focusable (arrow keys scroll it) but no indicator | inset teal outline |
| Primary button | Streamlit's teal ring was invisible against the teal fill | ink outline with 3 px offset, visible in `07-keyboard-focus.png` |
| Result region | Painted only; nothing announced | `ui.announce()` writes to a polite live region rendered before the form, so the same node is updated on rerun |

### What the keyboard journey does not cover

* It exercises the predict screen only; batch upload, the insights filters and the download buttons
  are reached by mouse in their own journeys and were not tab-walked.
* It checks that a live region exists, is polite and carries the result text. Whether a specific screen
  reader speaks it — and how it sounds — needs an assistive-technology session, which has not been run.
* Arrow keys are used for editing; free typing is covered indirectly (Streamlit commits typed values on
  blur, which the journey triggers by tabbing away).

### What the audit does not cover

* axe checks machine-detectable rules; it cannot judge whether a label is meaningful, whether reading
  order makes sense aloud, or whether a keyboard user can complete the form. A keyboard-only and
  screen-reader walkthrough is still outstanding.
* The scrollable dataframes draw rows into a canvas, so their cell text is not directly auditable; the
  accessible table text lives in the captions, which are audited.
* `best-practice` rules (not a WCAG success criterion) were not enabled; the audit is scoped to WCAG A/AA.

## Measured timings

See `docs/frontend_performance.md` for the measured cold/warm page loads and the
click-to-result time, including the caveats that apply to local single-user measurements.

## Not run

* **Third engine.** WebKit (Safari) was not installed or run, so behaviour there is unverified.
* **Screen-reader session.** No assistive-technology walkthrough has been performed; the axe audit
  (above) is the automated evidence and does not substitute for one.
* **Keyboard-only walkthrough of the other screens.** The predict form is walked end to end by
  `test_keyboard_only_prediction`; batch upload, insights filters and downloads were not tab-walked.
* **WCAG conformance claim.** Passing axe at A/AA is not a certification; only the audited rules on the
  audited states were tested.
* **Load or concurrency testing.** The UI is a single-user demonstration.
