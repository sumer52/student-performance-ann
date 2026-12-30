# Student Performance ANN → Explainable Prediction System

An educational, explainable prediction system for student-performance classification, supported by reproducible model comparisons and an API/dashboard workflow.

[Hosted Streamlit dashboard](https://drtpig7dufpitj8wgqutq9.streamlit.app/) · [Project case study](https://sumer-ai-engineering-lab.vercel.app/projects/student/) · [Developer portfolio](https://sumer-ai-engineering-lab.vercel.app/)

## Project snapshot

| Area | Overview |
| --- | --- |
| **Engineering focus** | Shared evaluation splits, benchmarked classifiers, calibration, SHAP explainability, frozen model artifacts and accessible inference workflows. |
| **Technology stack** | Python, scikit-learn, SHAP, Streamlit, FastAPI; TensorFlow/Keras training-time experiments. |
| **Current scope** | Educational prototype; never use the model for consequential student decisions. Dataset target-generation limitations remain. |

**Explore the repository:** [ML package](student_performance/) · [Training entry point](train.py) · [Tests](tests/) · [Demo guide](DEMO.md) · [Documentation](docs/)

> Documentation and source manifest review only. Existing test results and deployment links are historical evidence; no new runtime verification or production promotion is implied.


[![Tests](https://github.com/sumer52/student-performance-ann/actions/workflows/tests.yml/badge.svg)](https://github.com/sumer52/student-performance-ann/actions/workflows/tests.yml)
[![axe-core audit](docs/accessibility_badge.svg)](docs/accessibility_audit.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-0E7C6B.svg)](LICENSE)

*The Tests badge follows the default branch (it stays grey until the first run lands there). The
audit badge is a committed SVG that `scripts/build_audit_badge.py` generates from the axe reports in
`docs/`: its label names the rule set and its message counts findings across the audited states. It
is a measurement of those states, not a WCAG conformance certificate.*

An explainable, reproducible three-class student-performance classifier built from a 15,000-row
tabular dataset: eight model families compared on identical folds, isolated calibration, a frozen
evaluation partition, SHAP explanations, a checksum-verified release bundle, a batch/report workflow,
and a five-screen Streamlit application behind one shared FastAPI contract — with an axe-core
accessibility audit and a keyboard-only journey rather than an accessibility claim.

> **Educational prototype.** Predictions describe model output, not a student's worth, and must not be
> used for admissions, streaming, discipline, scholarships or any other consequential decision.
> The dataset's label-generation process is **undocumented** and may be synthetic or rule-based.

---

## Contents

| Section | What is there |
| --- | --- |
| [At a glance](#at-a-glance) | Task, data, protocol and current test/audit status on one screen |
| [Architecture](#architecture) | Package flow from config to bundle to API/UI/batch |
| [Quick start](#quick-start) · [Command contract](#command-contract) | Install, run, and every CLI command |
| [Data and target provenance](#data-and-target-provenance) · [Evaluation design](#evaluation-design) | What the data is, and how it is measured |
| [Results](#results) | Model comparison, frozen evaluation, calibration, ablations, drift |
| [API](#api) · [Application](#application) · [Accessibility](#accessibility) | How the model is served and what the interface does |
| [Operations](#operations) · [Deployment](#deployment) | Bundles, rollback, drift, tracking, runbook; the single-frontend hosting path |
| [Tests and CI](#tests-and-ci) · [Repository map](#repository-map) | How to verify it, and where everything lives |
| [Limitations](#limitations) · [Documentation](#documentation) | What it cannot do, and the full document set |
| [License](#license) | MIT for the code in this repository, and what it does not cover |

---

## At a glance

| | |
| --- | --- |
| Task | Retrospective three-class classification (`Low` / `Medium` / `High`) |
| Data | 15,000 rows · 10 numeric predictors · 1 identifier (excluded) · 0 missing · 0 duplicates |
| Protocol | 70 / 15 / 15 development / calibration / evaluation, stratified, seed 42, group-disjoint |
| Model selection | Mean development-fold macro F1 with a predeclared tie rule; evaluation rows never consulted |
| Families | Dummy, Logistic Regression, Random Forest, XGBoost, LightGBM, SVM, Gradient Boosting, ANN |
| Serving | One verified bundle → FastAPI, Streamlit, batch CSV, downloadable CSV/JSON reports |
| Interface | Five Streamlit screens built from one design system (`student_performance/ui.py`): Material Symbols icons, hero/status chips, probability and factor meters, explicit focus rings |
| Tests | 95 unit/integration/API/leakage tests (all passing) plus 7 Playwright browser journeys (including a keyboard-only pass) and 5 axe-core accessibility audits |
| Accessibility | axe-core 4.10.2 over WCAG 2.0–2.2 A/AA: **0 violations** on all six audited states in Chromium and Firefox; Tab/Enter-only journey, live-region result announcement |

<!-- BENCHMARK_RESULTS -->

| Release evidence (`reports/runs/full-release/`) | Value |
| --- | --- |
| Champion | `logistic_regression` (C = 0.985), selected inside the 0.005 tie window |
| Development CV macro F1 | **0.694 ± 0.008** (5 folds, 8,400 / 2,100 per fold) |
| Frozen evaluation macro F1 | **0.680** (95 % bootstrap 0.661 – 0.699, 2,250 rows) |
| Frozen evaluation accuracy | **0.677** (95 % bootstrap 0.658 – 0.696) |
| Expected calibration error | 0.026 (temperature scaling) |
| Majority-class baseline | macro F1 0.169, accuracy 0.340 |
| Full run | 84.5 min on this host, MLflow run logged, bundle `v2.0.0-full-release` verified |

## Architecture

```
configs/full.yaml ─┐
                   ▼
   student_performance/  (one package, one preprocessing contract)
   ┌────────────────────────────────────────────────────────────────────┐
   │ schema → data → splits → features → models → tuning → cv           │
   │                    │                 │                             │
   │              explain ← evaluation ← calibration                     │
   │                    │                                               │
   │                 bundle → service ──► FastAPI (api.py)              │
   │                                    ├─► Streamlit (app.py, 5 pages) │
   │                                    └─► batch CSV + reports         │
   └────────────────────────────────────────────────────────────────────┘
                   │
                   ▼
   reports/runs/<run_id>/  evidence, figures, OOF predictions, studies
   models/v2.0.0-<run_id>/ immutable bundle + checksums + reference profile
```

One pipeline (`EngineeredFeatures → SimpleImputer → StandardScaler → estimator`) is fitted inside
each training fold, serialised into the bundle, and reused unchanged by the API, UI, batch path and
offline inference. There is no second preprocessing implementation.

There is exactly one user interface: `app.py`, a Streamlit application whose five screens are
`st.navigation` pages. `api.py` is an optional JSON API over the same service, not a second interface;
the repository contains no React, Vue, Next.js, Svelte, template-engine or static-HTML frontend, and no
page is implemented twice.

## Quick start

POSIX shell:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
dvc pull                                          # restores the DVC-tracked dataset
python -m student_performance.cli validate --config configs/full.yaml
python -m student_performance.cli benchmark --config configs/smoke.yaml   # 2-5 min wiring check
python -m student_performance.cli benchmark --config configs/full.yaml    # full experiment
streamlit run app.py                              # http://127.0.0.1:8501
uvicorn api:app --host 127.0.0.1 --port 8000      # http://127.0.0.1:8000/docs
```

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
dvc pull
python -m student_performance.cli validate --config configs/full.yaml
python -m student_performance.cli benchmark --config configs/smoke.yaml
streamlit run app.py
uvicorn api:app --host 127.0.0.1 --port 8000
```

Container stack (needs a released bundle in `models/`):

```bash
docker compose build && docker compose up -d
curl -fsS http://127.0.0.1:8000/ready
open http://127.0.0.1:8501
```

`python train.py` remains a working entry point: it runs `benchmark` with the same profiles.

### Installed package

`pip install student-performance-ann` ships the `full` and `smoke` profiles, so the CLI works without a checkout:

```bash
python -m student_performance.cli validate                     # configs/full.yaml, else the packaged copy
python -m student_performance.cli validate --config my.yaml     # any profile you point at
```

Relative `paths` entries (`data`, `artifacts`, `reports`) resolve against the profile's project: the parent
of its `configs/` folder, the folder holding a hand-written profile, or the working directory for the
packaged default. They never resolve inside `site-packages`. The packaged copies in
`student_performance/configs/` mirror `configs/`, and `tests/test_config_resolution.py` fails when the two
drift.

## Command contract

| Command | Purpose |
| --- | --- |
| `python -m student_performance.cli validate --config configs/full.yaml` | Dataset contract, quality audits, frozen split manifest, leakage review |
| `python -m student_performance.cli benchmark --config configs/full.yaml` | Tuning, CV, calibration, frozen evaluation, explanations, release bundle |
| `python -m student_performance.cli evaluate --run-id <id>` | Re-score a frozen run; each look is appended to `evaluation_uses.json` |
| `python -m student_performance.cli report --run-id <id>` | Markdown report for a stored run |
| `python -m student_performance.cli monitor --window <csv>` | PSI/KS drift report plus HTML |
| `python -m student_performance.cli verify` | Bundle checksums + the 65-row upgrade ledger |
| `python -m student_performance.cli rollback --version <dir>` | Activate an earlier verified bundle |
| `python -m pytest -q` / `python -m pytest e2e -m browser -q` | Test suite / browser journeys and accessibility audits |

## Data and target provenance

* **Rows.** 15,000; one row per student record. No time, term or school column exists, so
  longitudinal dependence cannot be modelled and repeated-student grouping cannot be tested.
* **Target.** `performance_category` with the fixed order `Low, Medium, High`. The values are treated
  as nominal; no numeric distance is implied. Label provenance is unknown: nothing in the repository
  documents how the categories were produced.
* **Prediction time.** End of the reporting period. `internal_assessment_score`,
  `assignment_completion_pct` and `participation_score` are same-period measures, so this is
  retrospective classification, **not early warning**.
* **Immutable source.** `data/student_data.csv` is DVC-tracked (`.dvc` pointer, md5 in the pointer
  file) and never rewritten by the pipeline. Reported statistics come from the audit output, not from
  the prose in this README.
* **Historical claim reconciliation.** The earlier README described 15,000 rows, no missing values and
  no duplicates; the audit confirms all three for the current file. The earlier claim of a 70/15/15
  split with published metrics is preserved as a **legacy benchmark**: those rows were already
  inspected, so the old test split is not an untouched external test set.

## Evaluation design

1. **Audit first.** Schema/domain validation, missing-value policy, duplicate and contradictory-label
   detection, IQR and Isolation-Forest outlier flags, per-class counts, Pearson/Spearman matrices,
   single-feature leakage probes.
2. **Freeze the split.** 70/15/15 stratified by label, seed 42, built from row-content hashes only.
   Duplicate predictor vectors force a group-disjoint split. The manifest (with sha256) lives in
   `reports/splits/` and is asserted disjoint and complete.
3. **Tune on development folds only.** Five shared stratified folds; every pipeline refits imputation,
   scaling and the estimator inside the fold; ANN early stopping uses an internal split of the fold's
   training rows.
4. **Select, then calibrate.** The champion is the highest mean development macro F1 within a 0.005 tie
   window (simpler, then faster, wins). Calibration method (identity / temperature) is compared on
   development folds and fitted once on the reserved calibration partition; the base model is not
   refit afterwards.
5. **Evaluate once.** A single frozen pass on the evaluation partition, with percentile bootstrap
   intervals over student rows. Re-running `evaluate` records every additional look.
6. **Report honestly.** Every metric carries its partition, sample size, dataset hash, split hash and
   run id. Fold standard deviations are not confidence intervals. Budget exhaustion, failed trials and
   unimplemented paths are recorded in the ledger.

## Results

Everything below comes from `reports/runs/full-release/` (run id `full-release`, 2026-12-05).
The numbers were written by the pipeline, not transcribed by hand; the JSON files next to each
section are the source.

### Model comparison (development folds only)

| Rank | Model | CV macro F1 (mean ± SD) | Accuracy | Log loss | Fit time (5 folds) | Trials |
|---|---|---|---|---|---|---|
| 1 | Feed-forward ANN | 0.695 ± 0.008 | 0.691 ± 0.008 | 0.657 | 115 s | 4 |
| 2 | Logistic Regression **(selected)** | 0.694 ± 0.008 | 0.692 ± 0.007 | 0.651 | 3 s | 5 |
| 3 | SVM (RBF) | 0.693 ± 0.009 | 0.691 ± 0.008 | 0.671 | 504 s | 2 |
| 4 | XGBoost | 0.685 ± 0.007 | 0.682 ± 0.008 | 0.674 | 69 s | 6 |
| 5 | LightGBM | 0.676 ± 0.013 | 0.673 ± 0.014 | 0.700 | 26 s | 6 |
| 6 | Random Forest | 0.672 ± 0.016 | 0.669 ± 0.017 | 0.710 | 204 s | 5 |
| 7 | Gradient Boosting | 0.672 ± 0.012 | 0.670 ± 0.012 | 0.724 | 86 s | 3 |
| 8 | Dummy (majority class) | 0.169 ± 0.000 | 0.340 ± 0.000 | 23.79 | 1 s | 0 |

The ANN and the logistic regression are 0.0014 apart — inside the predeclared 0.005 tie window, so
the simpler and much faster model wins. All six tree/boosting families land 0.02–0.03 below them;
the gap is larger than the fold spread, so it is not noise.

### Frozen evaluation (single pass, 2,250 rows)

| Metric | Value |
| --- | --- |
| Macro F1 | 0.680 (95 % bootstrap 0.661 – 0.699) |
| Accuracy | 0.677 (95 % bootstrap 0.658 – 0.696) |
| Log loss | 0.6766 |
| Multiclass Brier | 0.414 |
| Expected calibration error | 0.0262 |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Low | 0.767 | 0.709 | 0.737 | 742 |
| Medium | 0.537 | 0.574 | 0.555 | 765 |
| High | 0.747 | 0.751 | 0.749 | 743 |

The middle class is the weak point: it is bounded by the two extremes and its predictions are
where most of the confusion sits (`figures/evaluation_confusion.png`).

### Calibration

Temperature scaling had the lower mean development log loss (0.65089 vs 0.65134 for identity) and
was fitted once on the calibration partition. On the untouched evaluation partition it changed
log loss from 0.67658 to 0.67659 and ECE from 0.0260 to 0.0262 — i.e. **it made no measurable
difference**. The base model was already close to calibrated; the honest reading is that the
calibrator was neutral here, not that it helped.

### Legacy comparison

The preserved 2025 ANN artifact (`models/student_performance.keras`) scores macro F1 0.686 and
accuracy 0.682 on the same evaluation rows, uncalibrated (log loss 0.670, ECE 0.029). Its own
training split may overlap the evaluation partition, so this is **not** a like-for-like benchmark;
it is recorded as legacy evidence only.

### Seed variation

On a fixed 85/15 development split: logistic regression 0.687 (identical across five seeds — it is
deterministic), ANN 0.677 ± 0.005. The ANN's single-fold ablation numbers move by roughly the same
amount across configurations, which is why those ablations are reported as single-fold evidence.

### ANN ablations (development fold 0 only)

| Experiment | Setting | Macro F1 | Log loss | Epochs |
| --- | --- | ---: | ---: | ---: |
| Widths | 32-16 / 64-32 / 128-64-32 | 0.7013 / 0.7058 / **0.7073** | 0.634 / 0.636 / 0.635 | 49 / 35 / 21 |
| Batch normalisation | off / **on** | 0.7073 / 0.7085 | 0.6347 / 0.6373 | 21 / 28 |
| Dropout | 0.0 / 0.1 / 0.2 / **0.3** | 0.7067 / 0.7069 / 0.7039 / 0.7121 | 0.637 / 0.633 / 0.635 / 0.634 | 15 / 26 / 21 / 33 |
| Optimiser | **Adam** / SGD / RMSprop | 0.7073 / 0.7034 / 0.7104 | 0.6347 / 0.6369 / 0.6342 | 21 / 100 / 21 |

Differences of ±0.005 here are within single-fold noise and should not be read as architecture
recommendations. Early stopping (patience 12 on validation loss) and the learning-rate schedule
trigger in every run; the recorded histories are in `ann_experiments.json`.

### Feature engineering ablation

On identical folds the engineered features are worth **+0.0003 macro F1** for logistic regression
(0.6940 → 0.6943) and +0.0003 for the forest; they are retained because the decision was taken on
development evidence, but the honest summary is that the hand-built interaction terms add nothing
measurable on this dataset.

### Explanations and drift

Permutation importance (10 repeats, evaluation rows) puts `study_hours_per_week` far ahead
(0.259 macro-F1 drop), then `previous_score` (0.060) and `participation_score` (0.054); SHAP
agrees on the ordering. These are associations in the model, not causes of a student's result.

Drift monitoring on the frozen dataset: a normal 500-row window stays `normal` (worst PSI 0.034),
a synthetically shifted window raises `alert` (attendance PSI 12.46), and a 50-row window reports
`insufficient_data` instead of a misleading score.

### Machine-readable evidence

| What | Where |
| --- | --- |
| Comparison table | `reports/runs/full-release/model_comparison.{json,csv,md}` |
| Evaluation + bootstrap | `reports/runs/full-release/evaluation.json` |
| Calibration selection and fit | `reports/runs/full-release/calibration.json` |
| Tuning studies, per family | `reports/runs/full-release/tuning/*.json` |
| Out-of-fold predictions | `reports/runs/full-release/metrics/cv_*.json`, `predictions/` |
| Seeds, ablations, monitoring, explanations | `seeds.json`, `features_ablation.json`, `monitoring_scenarios.json`, `explanation_summary.json` |
| Release manifest | `models/v2.0.0-full-release/manifest.json` + `reports/runs/full-release/release.json` |

## API

Interactive documentation: `/docs` · schema: `/openapi.json` · examples:
[`docs/api_examples.md`](docs/api_examples.md).

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' -d @data/example_request.json
curl -fsS -X POST 'http://127.0.0.1:8000/predict/batch/csv' \
  -H 'content-type: text/csv' --data-binary @batch.csv
```

Errors are stable JSON with a `request_id`: 422 for impossible values / unknown fields / bad CSV,
503 when no verified bundle can be served, 500 without leaking internals. Values outside the training
range are accepted and flagged; only domain-impossible values are rejected.

## Application

Five screens share one model: **Overview** (default), **Predict**, **Batch predictions**,
**Model insights**, **About / Data**. Every screen is built from the helpers in
`student_performance/ui.py` — one token stylesheet, hero with status chips, Material Symbols icons,
probability and factor meters, class badges — so a change to the design system restyles the whole app
instead of one page. Tokens, components and the accessibility targets are documented in
[`DESIGN.md`](DESIGN.md); screenshots are in `docs/screenshots/`.

![Overview](docs/screenshots/01-overview.png)

| Prediction | Explanation |
| --- | --- |
| ![Predict result](docs/screenshots/02-predict-result.png) | ![Explanation](docs/screenshots/03-explanation.png) |

| Batch rejection | Batch results |
| --- | --- |
| ![Rejected upload](docs/screenshots/04-batch-rejected.png) | ![Batch results](docs/screenshots/05-batch-results.png) |

| Model insights | Phone layout (360 px) |
| --- | --- |
| ![Model insights](docs/screenshots/04-insights.png) | ![Predict at 360 px](docs/screenshots/06-predict-phone-360.png) |

![Keyboard focus ring on the primary action](docs/screenshots/07-keyboard-focus.png)

*The last capture is the predict form after a keyboard-only pass: every field edited with the arrow
keys, Generate prediction focused, its ink focus ring visible against the teal button.*

All screenshots were captured by the Playwright journeys in `e2e/test_app.py` on Chromium (1280×900,
with `06-predict-phone-360.png` at 360 px); the same journeys write their captures to
`docs/screenshots/firefox/` when run with `SPA_BROWSER=firefox`. Page-load and click-to-result timings
are in [`docs/frontend_performance.md`](docs/frontend_performance.md); validation notes, including what
was not tested, are in [`docs/frontend_validation.md`](docs/frontend_validation.md).

## Accessibility

Accessibility is measured, not asserted. The badge above is generated from the reports quoted in this
section (`python scripts/build_audit_badge.py`), and `tests/test_audit_badge.py` fails if the
committed badge stops matching them, so it cannot drift into a stronger claim than the audit
supports. `e2e/test_accessibility.py` injects a vendored axe-core 4.10.2
into the running app and audits six rendered states — overview, predict form, prediction result,
explanation, model insights, about — against the WCAG 2.0, 2.1 and 2.2 A/AA rule tags. The last run on
both engines reported **zero violations**; the raw output is committed as
[`docs/accessibility_audit.json`](docs/accessibility_audit.json) and
[`docs/accessibility_audit-firefox.json`](docs/accessibility_audit-firefox.json).

`e2e/test_app.py::test_keyboard_only_prediction` completes the form with Tab, arrow keys and Enter
alone: every field is reached once in document order, every stop carries a visible focus indicator, and
the result is announced through a polite live region (`role="status"`), not only painted. That journey
is what added the input, sidebar, main-region and primary-button focus rings.

| What | Where |
| --- | --- |
| Audit result (every screen, both engines) | `docs/accessibility_audit.json`, `docs/accessibility_audit-firefox.json` |
| Defects found and fixed | [`docs/frontend_validation.md`](docs/frontend_validation.md) — contrast, missing `alt`, invisible focus |
| Design tokens and component contracts | [`DESIGN.md`](DESIGN.md) |
| Ledger row | item 54 in [`docs/upgrade_status.csv`](docs/upgrade_status.csv) |

Not covered: axe checks machine-detectable rules only, and no screen-reader session has been run. The
keyboard journey walks the predict screen but not batch upload, the insights filters or the downloads.

## Operations

* **Bundles.** `models/v2.0.0-<run_id>/` holds the base model, calibrator, schema, imputer statistics,
  reference profile and a manifest with per-file sha256. `models/active.json` points at the active
  version; `/ready` fails on a checksum, schema or class-order mismatch.
* **Rollback.** `cli rollback --version <dir>` re-verifies and repoints `active.json`.
* **Drift.** PSI on fixed reference bins (warn ≥ 0.10, alert ≥ 0.25) plus KS with an advisory p-value;
  windows below 200 rows report `insufficient_data`, never `normal`. A drift flag is not proof of lost
  accuracy — outcome labels are required for that.
* **Tracking.** MLflow logs parameters, fold metrics, evaluation metrics and the comparison artifact to
  a local SQLite store (`reports/mlflow.db`).
* **Runbook.** [`docs/runbook.md`](docs/runbook.md).

## Deployment

Hosted instances run the same Streamlit application; nothing is reimplemented for the web. The root
`requirements.txt` is the runtime set (`numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `shap`,
`streamlit`), so any platform that installs it gets the interface and the served bundle without
TensorFlow, MLflow, DVC, Optuna, Jupyter or pytest — whatever entry file the platform resolves.
Training, experiments and tests install `requirements-dev.txt`, which includes the runtime file first.

**Streamlit Community Cloud.** Push the branch, create an app from this repository, then set:

| Field | Value |
| --- | --- |
| Main file path | `deploy/cloud_app.py` (or `app.py` — both work now) |
| Python version | the platform default (now **3.14**) or `3.12` — both are covered by CI; the choice cannot be changed after the first deploy |
| Secrets | none — the app reads only committed files |

Community Cloud copies the repository and runs from its root, so `models/`, `reports/` and
`.streamlit/config.toml` resolve exactly as they do locally. The released bundle
`models/v2.0.0-full-release` and the evidence in `reports/runs/full-release/` are committed, and
`models/active.json` is verified against its manifest checksums at start-up.

Verified on a clean `git archive` of this branch in a fresh virtual environment containing only
`requirements.txt` (no TensorFlow, every compiled dependency available as a `cp314` wheel):
`/_stcore/health` answered 200 and the full
browser suite passed against it (12 passed, Chromium), covering navigation, prediction, the SHAP
explanation, batch upload and download, the 360 px layout, the keyboard-only journey and the axe audits.
Free-tier limits (about 2.7 GB RAM, sleep after 12 h of no traffic) are the platform's published
numbers, not measurements taken here; the served bundle is a scikit-learn pipeline, not the ANN.

Differences from a local checkout on a hosted instance: `data/student_data.csv` is DVC-tracked and not
committed, so the SHAP background sample falls back to a single midpoint profile and the "Explain this
prediction" factors are coarser than locally; the batch upload, downloads and every evidence screen are
unaffected. A separately hosted Streamlit dashboard is linked above. This link is a demo reference, not fresh confirmation of hosting availability or successful inference.

## Tests and CI

| Layer | What it proves | How to run it |
| --- | --- | --- |
| `tests/` (89) | Feature contract, fold isolation, leakage probes, calibration, probability validity, bundle verification, batch validation, report escaping, monitoring states, API errors, service/bundle parity, an end-to-end fit → export → reload → infer path, and badge/report consistency | `python -m pytest -q` |
| `e2e/test_app.py` (7) | Navigation, prediction, explanation, rejected upload, batch download, 360 px layout, keyboard-only completion | `python -m pytest e2e -m browser -q` |
| `e2e/test_accessibility.py` (5) | axe-core 4.10.2, WCAG 2.0–2.2 A/AA, six rendered states, zero serious/critical findings | same command, or the file on its own |
| `cli verify` | Bundle checksums and every ledger row's evidence path | `python -m student_performance.cli verify` |

The browser suites need a running app and Playwright browsers:

```bash
pip install playwright && playwright install chromium firefox
streamlit run app.py --server.headless true --server.port 8501 &
python -m pytest e2e -m browser -q                                       # Chromium, 127.0.0.1:8501
SPA_BROWSER=firefox SPA_UI_URL=http://127.0.0.1:8501 python -m pytest e2e -m browser -q
```

They are skipped, not passed, when Playwright or the selected browser is missing. Chromium 140 and
Firefox 141 both run the full set green (12 passed each: 7 journeys and 5 audits). Notes and the
per-journey results live in [`docs/frontend_validation.md`](docs/frontend_validation.md) and
[`e2e/README.md`](e2e/README.md).

`.github/workflows/tests.yml` runs byte-compilation, DVC dataset restore, validation, the unit suite,
the bundle/ledger verification and the API container build on Python 3.13;
`.github/workflows/benchmark.yml` is a manual full run that uploads evidence and never replaces a
champion artifact; `.github/workflows/hosted.yml` installs the deployment `requirements.txt` on Python
3.12, asserts the training stack stayed out, loads the released bundle and boots
`deploy/cloud_app.py`, so the hosting path is checked on every pull request. The Tests badge follows the default branch, so it reflects `main` once these
commits land there; every run so far is recorded in [`docs/ci_status.md`](docs/ci_status.md).

## Repository map

```
app.py                     Streamlit entry point (five pages)
api.py / inference.py      FastAPI and backward-compatible inference entry points
train.py                   compatibility wrapper around the benchmark
legacy_train.py            preserved original single-run script (legacy evidence)
student_performance/       package: schema, data, splits, features, models, tuning, cv,
                           calibration, evaluation, explain, bundle, service, batch,
                           monitoring, api, ui, pipeline, cli
  ui.py                    design system: tokens, hero, section headings, meters, badges
.streamlit/config.toml     theme: colours, Inter typography, radii, chart palette
deploy/                    hosted entry point (cloud_app.py) that runs app.py from the repo root
e2e/                       Playwright journeys, axe-core audits, vendored axe-core, screenshots
scripts/                   build_ledger.py, build_audit_badge.py, measure_frontend.py, verify_api.sh
configs/                   full and smoke profiles (copies ship inside the package)
reports/                   runs, validation, splits, legacy evidence, markdown reports
models/                    legacy artifact + active v2 bundles
docs/                      data card, model card, runbook, ledger, API examples,
                           frontend validation and performance, audit JSON, screenshots
```

## Limitations

* Labels are supplied and their provenance is unknown; metrics measure agreement with those labels,
  not causal student outcomes.
* Same-period assessment features make this retrospective classification; it is not early warning.
* The evaluation partition is frozen but the dataset itself was inspected during development, so scores
  are internally honest rather than externally validated.
* Explanations are SHAP associations in probability units; they are not causes and do not justify
  interventions.
* A single dataset with no time column cannot support drift-in-accuracy claims; only input and
  prediction drift are monitored.
* [`deploy/cloud_app.py`](deploy/cloud_app.py) is the documented hosting entry point (see [Deployment](#deployment)). A separately hosted demo is linked above; the current model and full hosted inference still require independent runtime verification.

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/data_card.md`](docs/data_card.md) | Dataset, target, availability and unknowns |
| [`docs/model_card.md`](docs/model_card.md) | Champion, evidence, intended use, limits |
| [`reports/model_comparison.md`](reports/model_comparison.md) | Development CV table and selection rule |
| [`reports/evaluation_report_v2.md`](reports/evaluation_report_v2.md) | Frozen evaluation results |
| [`reports/error_analysis.md`](reports/error_analysis.md) | Out-of-fold mistakes and Medium-class confusion |
| [`reports/ann_analysis.md`](reports/ann_analysis.md) | Architecture, batch-norm, dropout and optimizer ablations |
| [`DESIGN.md`](DESIGN.md) | Navigation, tokens, components, iconography, accessibility targets |
| [`docs/frontend_validation.md`](docs/frontend_validation.md) | Journeys on both engines, axe audit, keyboard journey, defects and non-coverage |
| [`docs/frontend_performance.md`](docs/frontend_performance.md) | Measured page-load and click-to-result timings, with caveats |
| [`docs/accessibility_audit.json`](docs/accessibility_audit.json) | Raw axe-core output: rules, screens, violations, targets |
| [`docs/ci_status.md`](docs/ci_status.md) | CI runs, jobs and the bundle-newline failure kept for the record |
| [`docs/upgrade_status.csv`](docs/upgrade_status.csv) | 65-row ledger with status, paths, commands and evidence |
| [`docs/implementation_plan.md`](docs/implementation_plan.md) | Protocol, architecture and deviations |
| [`LICENSE`](LICENSE) | MIT terms for the code in this repository |

## License

Released under the [MIT License](LICENSE) — © 2026 sumer52. The grant covers the source code,
configuration, tests, documentation and the reports and model bundle produced by that code.

Two things sit outside it, so check before redistributing:

* `data/student_data.csv` itself is gitignored and only referenced by the DVC pointer
  `data/student_data.csv.dvc`; its provenance is undocumented (see
  [Data and target provenance](#data-and-target-provenance)), so the MIT grant makes no claim about
  the rights to that file or to the model trained on it.
* `e2e/vendor/axe.min.js` is axe-core, licensed MPL-2.0, with its licence text beside it in
  `e2e/vendor/axe-core.LICENSE`.
