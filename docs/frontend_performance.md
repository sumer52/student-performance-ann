# Front-end performance

Measured 2026-12-06 19:49 UTC on this host with
Playwright 140.0.7339.16 (Chromium), viewport 1280x900, Python 3.13.7,
server `streamlit run app.py` on `http://127.0.0.1:8520` serving bundle `v2.0.0-full-release`.
Cold = first navigation of the session; warm = mean of the remaining runs (3 runs per page). Times are wall-clock from `goto` to the first `h1`,
so they include Streamlit's websocket handshake and the first script run.

| Page | Cold load (ms) | Warm load mean (ms) | Warm load max (ms) |
| --- | ---: | ---: | ---: |
| `/overview` | 3,743 | 1,657 | 1,710 |
| `/predict` | 2,187 | 1,401 | 1,420 |
| `/batch` | 1,276 | 1,053 | 1,071 |
| `/insights` | 1,952 | 2,604 | 2,692 |
| `/about` | 3,835 | 4,183 | 5,805 |

| Interaction | Mean (ms) | Runs |
| --- | ---: | ---: |
| Generate prediction (click → result rendered) | 475 | 3 |

## What this does and does not say

* These are local, single-user, warm-cache numbers. They do not predict behaviour over a
  network, under concurrency, or on a slower machine.
* The first cold load includes Streamlit's own bootstrap; it is the slowest number here.
* No performance budget or regression threshold is claimed: the table is a measurement, not
  a pass/fail gate.
* The batch workflow was measured through the browser tests (upload → preview → results) and
  is not part of the timing table because it depends on the uploaded file size.
