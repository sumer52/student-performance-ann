# Student Performance ANN → Explainable Prediction System

[![Tests](https://github.com/sumer52/student-performance-ann/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sumer52/student-performance-ann/actions/workflows/tests.yml)

An explainable, reproducible three-class student-performance classifier built from a 15,000-row
tabular dataset: eight model families compared on identical folds, isolated calibration, a frozen
evaluation partition, SHAP explanations, a checksum-verified release bundle, a batch/report workflow
and a five-screen Streamlit application behind one shared FastAPI contract.

> **Educational prototype.** Predictions describe model output, not a student's worth, and must not be
> used for admissions, streaming, discipline, scholarships or any other consequential decision.
> The dataset's label-generation process is **undocumented** and may be synthetic or rule-based.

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
| Tests | 84 unit/integration/API/leakage tests (all passing) plus 7 Playwright browser journeys (including a keyboard-only pass) and 5 axe-core accessibility audits |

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

## Quick start

POSIX shell:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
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
pip install -r requirements.txt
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
**Model insights**, **About / Data**. Design tokens, navigation and accessibility targets are in
[`DESIGN.md`](DESIGN.md); screenshots are in `docs/screenshots/`.

![Overview](docs/screenshots/01-overview.png)

| Prediction | Explanation |
| --- | --- |
| ![Predict result](docs/screenshots/02-predict-result.png) | ![Explanation](docs/screenshots/03-explanation.png) |

| Batch rejection | Batch results |
| --- | --- |
| ![Rejected upload](docs/screenshots/04-batch-rejected.png) | ![Batch results](docs/screenshots/05-batch-results.png) |

All screenshots were captured by the Playwright journeys in `e2e/test_app.py` on Chromium
(1280×900, with `06-predict-phone-360.png` at 360 px). Validation notes, including what was not
tested, are in [`docs/frontend_validation.md`](docs/frontend_validation.md).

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

## Tests and CI

* `tests/` covers the feature contract, fold isolation, leakage probes, calibration, probability
  validity, bundle verification, batch validation, report escaping, monitoring states, API errors,
  service/bundle parity and an end-to-end fit → export → reload → infer path.
* `.github/workflows/tests.yml` runs byte-compilation, dataset validation and the suite on Python 3.13,
  then builds the API container.
* `.github/workflows/benchmark.yml` is a manual full run that uploads evidence and never replaces a
  champion artifact.
* `e2e/` holds the Playwright journeys (skipped when browsers are unavailable).

## Repository map

```
app.py                     Streamlit entry point (five pages)
api.py / inference.py      FastAPI and backward-compatible inference entry points
train.py                   compatibility wrapper around the benchmark
legacy_train.py            preserved original single-run script (legacy evidence)
student_performance/       package: schema, data, splits, features, models, tuning, cv,
                           calibration, evaluation, explain, bundle, service, batch,
                           monitoring, api, ui, pipeline, cli
configs/                   full and smoke profiles
reports/                   runs, validation, splits, legacy evidence, markdown reports
models/                    legacy artifact + active v2 bundles
docs/                      data card, model card, runbook, ledger, API examples, screenshots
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
* No hosted deployment is claimed: item 50 ships a deployable package and runbook, and stays blocked
  until a destination is authorised.

## Documentation

| Document | Contents |
| --- | --- |
| [`docs/data_card.md`](docs/data_card.md) | Dataset, target, availability and unknowns |
| [`docs/model_card.md`](docs/model_card.md) | Champion, evidence, intended use, limits |
| [`reports/model_comparison.md`](reports/model_comparison.md) | Development CV table and selection rule |
| [`reports/evaluation_report_v2.md`](reports/evaluation_report_v2.md) | Frozen evaluation results |
| [`reports/error_analysis.md`](reports/error_analysis.md) | Out-of-fold mistakes and Medium-class confusion |
| [`reports/ann_analysis.md`](reports/ann_analysis.md) | Architecture, batch-norm, dropout and optimizer ablations |
| [`docs/upgrade_status.csv`](docs/upgrade_status.csv) | 65-row ledger with status, paths, commands and evidence |
| [`docs/implementation_plan.md`](docs/implementation_plan.md) | Protocol, architecture and deviations |
