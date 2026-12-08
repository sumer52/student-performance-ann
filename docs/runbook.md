# Runbook

## Setup

POSIX:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
dvc pull            # restores the DVC-tracked dataset
```

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
dvc pull
```

## Commands

| Command | Purpose | Typical duration |
| --- | --- | --- |
| `python -m student_performance.cli validate --config configs/full.yaml` | Gate A: dataset contract, audits, frozen split, leakage | < 1 min |
| `python -m student_performance.cli benchmark --config configs/smoke.yaml` | Wiring check on a 900-row fixture | 2–5 min |
| `python -m student_performance.cli benchmark --config configs/full.yaml` | Full experiment, release bundle | 30–60 min CPU |
| `python -m student_performance.cli evaluate --run-id <id>` | Re-score the frozen evaluation partition (recorded) | < 1 min |
| `python -m student_performance.cli report --run-id <id>` | Markdown report for a stored run | seconds |
| `python -m student_performance.cli monitor --window <csv>` | PSI/KS drift report plus HTML | seconds |
| `python -m student_performance.cli verify` | Bundle checksums and the 65-row ledger | seconds |
| `python -m student_performance.cli rollback --version <dir>` | Activate an earlier verified bundle | seconds |
| `streamlit run app.py` | Five-screen UI on :8501 | — |
| `uvicorn api:app --host 127.0.0.1 --port 8000` | API plus `/docs` | — |
| `python -m pytest -q` | Unit, integration, API and leakage tests | 1–3 min |

`python train.py` remains a wrapper around the benchmark command.

## Release layout

```
models/
  active.json                  # pointer: {model_version, path, activated_utc, run_id}
  v2.0.0-<run_id>/             # immutable bundle
    manifest.json              # checksums, provenance, params, calibration, evaluation summary
    model_base.joblib|.keras
    model_base.json            # ANN config, imputer/scaler statistics, history
    model_calibrator.joblib
    schema.json
    reference_profile.json
    imputer.json
  student_performance.keras    # legacy artifact (untouched)
  scaler.joblib
  metadata.json
```

Readiness requires `manifest.json` checksums to verify, the class order to match `Low/Medium/High`, and
the feature list to match the contract. Any mismatch makes `/ready` return 503 and disables predictions
in the UI.

## Deploy (local containers)

```bash
docker compose build
docker compose up -d
curl -fsS http://127.0.0.1:8000/ready
curl -fsS -X POST http://127.0.0.1:8000/predict -H 'content-type: application/json' -d @data/example_request.json
open http://127.0.0.1:8501
```

Rollback: `python -m student_performance.cli rollback --version v2.0.0-<earlier>` then restart the
containers (they mount `models/` read-only).

## Monitoring

* Reference profile: `models/v2.0.0-<run>/reference_profile.json` (development partition, 10 quantile
  bins).
* PSI thresholds: warn ≥ 0.10, alert ≥ 0.25, minimum window 200 rows; below that the status is
  `insufficient_data`, not `normal`.
* KS is reported with its p-value as advisory only (multiple testing, correlated rows).
* A drift signal is not proof of lost accuracy. Outcome-based monitoring needs labels that arrive later;
  this repository has no outcome feed, so that path is documented and unimplemented.

## Troubleshooting

| Symptom | Cause | Action |
| --- | --- | --- |
| `/ready` 503 with `checksum mismatch` | bundle edited or partially copied | `cli verify`, re-run the benchmark or roll back |
| UI shows "Serving the legacy artifact" | no `models/active.json` | run the benchmark |
| `benchmark` exits at validation | dataset violates the contract | read `reports/validation/data_quality.json`, fix the source (never the audit) |
| Optuna study exists | same run id reused | use a new `--run-id`; studies are never resumed across datasets |
| Docker build cannot reach the network | offline host | build on a connected host; the CI workflow builds the image |

## Data refresh

1. Put the new file at `data/student_data.csv`, run `dvc add data/student_data.csv` and `dvc push`.
2. Run `cli validate`; a schema change fails loudly.
3. Run a new benchmark with a new run id. Never overwrite `models/v2.0.0-<old>`; a new version directory
   is created and `active.json` moves.
