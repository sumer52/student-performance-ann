# Browser evidence

These tests drive the real Streamlit app with Playwright. They are skipped when
Playwright or its browsers are unavailable, so an unrun suite is never reported as a pass.

```bash
pip install playwright
playwright install chromium
streamlit run app.py --server.headless true --server.port 8501 &
python -m pytest e2e -m browser -q
```

Environment:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SPA_UI_URL` | `http://127.0.0.1:8501` | Streamlit base URL |
| `SPA_BROWSER` | `chromium` | Browser channel |

Covered journeys: navigation across all five screens, sample-profile prediction, explanation
panel, rejected CSV, successful batch with a downloaded report, and a 360px-wide layout check for
horizontal overflow. Screenshots are written to `docs/screenshots/`.

A second-browser run (Firefox/WebKit) uses the same suite with `SPA_BROWSER` switched; results are
recorded in the upgrade ledger only when actually executed.
