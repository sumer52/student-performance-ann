# Browser evidence

These tests drive the real Streamlit app with Playwright. They are skipped when
Playwright or its browsers are unavailable, so an unrun suite is never reported as a pass.

```bash
pip install playwright
playwright install chromium firefox
streamlit run app.py --server.headless true --server.port 8501 &
python -m pytest e2e -m browser -q                              # Chromium
SPA_BROWSER=firefox python -m pytest e2e -m browser -q          # Firefox
```

Environment:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SPA_UI_URL` | `http://127.0.0.1:8501` | Streamlit base URL |
| `SPA_BROWSER` | `chromium` | Browser channel |

Covered journeys: navigation across all five screens, sample-profile prediction, explanation
panel, rejected CSV, successful batch with a downloaded report, a 360px-wide layout check for
horizontal overflow, and a keyboard-only run through the predict form. Screenshots are written to
`docs/screenshots/` for Chromium and to `docs/screenshots/<engine>/` for any other engine, so the
committed set stays one browser.

## Accessibility audit

`test_accessibility.py` runs [axe-core](https://github.com/dequelabs/axe-core) 4.10.2 against every
screen and the prediction/explanation states, using the `wcag2a`, `wcag2aa`, `wcag21a`, `wcag21aa`,
`wcag22a` and `wcag22aa` rule tags. The engine is vendored at `e2e/vendor/axe.min.js` (MPL-2.0, see
`e2e/vendor/axe-core.LICENSE`) so the audit needs no Node install and pins the rule set it was
written against.

```bash
python -m pytest e2e/test_accessibility.py -m browser -q
SPA_BROWSER=firefox python -m pytest e2e/test_accessibility.py -m browser -q
```

The run writes `docs/accessibility_audit.json` (Chromium) or
`docs/accessibility_audit-<engine>.json` (any other engine): engine, axe version, rule tags, every
violation with its impact, target selector and failure summary. Any `serious` or `critical`
violation fails the test; lower impacts are recorded in the report so they cannot disappear quietly.

After both engine runs, refresh the README badge from the reports:

```bash
python scripts/build_audit_badge.py     # writes docs/accessibility_badge.json
```

`tests/test_audit_badge.py` fails when that committed badge no longer matches the reports, so the
badge cannot outlive the evidence behind it.

Chromium 140 and Firefox 141 have both run the full suite green (12 passed each: 7 journeys and 5
audits, 78 s and 179 s on this host) with zero axe violations; `docs/frontend_validation.md` records
the per-journey result. WebKit has not been run. axe checks machine-detectable rules only; the
keyboard path is covered by `test_keyboard_only_prediction`, but no screen-reader session has been
performed and that remains listed as outstanding.
