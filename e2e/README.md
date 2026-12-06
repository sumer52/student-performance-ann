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
panel, rejected CSV, successful batch with a downloaded report, and a 360px-wide layout check for
horizontal overflow. Screenshots are written to `docs/screenshots/` for Chromium and to
`docs/screenshots/<engine>/` for any other engine, so the committed set stays one browser.

Chromium 140 and Firefox 141 have both run the full suite green (6 passed each, 54 s and 172 s on
this host); `docs/frontend_validation.md` records the per-journey result. WebKit has not been run.
