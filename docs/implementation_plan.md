# Implementation plan

Scope: the 50 core upgrades plus 15 frontend additions (65 items). Status for every item lives in
`docs/upgrade_status.csv`; this file records the plan and the frozen protocol behind the evidence.

## Starting point (audited before changes)

* Base commit `356e8a4` on `main`; clean working tree; repository `sumer52/student-performance-ann`.
* Existing files: `train.py` (single 70/15/15 run writing `reports/evidence.json`), `inference.py`
  (module-level Keras load), `api.py` (three routes), `app.py` (single form), `models/metadata.json`,
  `models/student_performance.keras`, `tests/test_predictor.py` (5 unittest cases).
* Dependency reality: Python 3.13.7, TensorFlow 2.22, scikit-learn 1.9, pandas 3.1, Optuna 5.1,
  MLflow 3.18, DVC 3.67, SHAP 0.54, XGBoost 3.4, LightGBM 4.7, Docker 29. CPU only.
* Data reality: 15,000 rows, 10 numeric features, one identifier, three classes
  (4,950 / 5,100 / 4,950), zero missing values, zero duplicate rows. The historical claim of 15,000 rows
  and no missing values is therefore confirmed; the claim of a student-level longitudinal structure is
  not (no time column exists).

## Architecture

```
configs/{full,smoke}.yaml
        │
        ▼
student_performance/  schema ─ data ─ splits ─ features
        │                 │        │
        │              tuning ── cv ── models ── calibration
        │                 │        │
        │              explain ─ evaluation ─ bundle ─ service
        ▼                                            │
cli.py ── reports/runs/<run_id>/…                     ├── api.py (FastAPI)
              models/v2.0.0-<run_id>/                 └── app.py (Streamlit)
```

One preprocessing contract (`EngineeredFeatures → SimpleImputer → StandardScaler → estimator`) is
serialised inside the bundle; the API, UI, batch path and offline inference all call the same
`PredictionService`.

## Frozen protocol

1. **Prediction time.** End of the reporting period. `internal_assessment_score`,
   `assignment_completion_pct` and `participation_score` are same-period, so this is retrospective
   classification, not early warning.
2. **Partitions.** 70% development / 15% calibration / 15% evaluation, stratified, seed 42, built from
   row-content hashes only; duplicate predictor vectors are kept in one partition. The manifest is
   written to `reports/splits/` with a sha256 and asserted disjoint and complete.
3. **Cross-validation.** Five stratified folds over development rows only; every pipeline is rebuilt and
   refit per fold; imputation and scaling are fitted inside the fold. ANN early stopping uses an
   internal split of the fold's training rows.
4. **Selection.** Mean development-fold macro F1. Ties within 0.005 macro F1 go to the simpler family
   (dummy < logistic < svm < random forest < gradient boosting < lightgbm < xgboost < ann), then to the
   faster one. Evaluation rows are never consulted.
5. **Calibration.** Candidate methods (identity, temperature) compared on development folds; the winner
   is fitted once on the reserved calibration partition. The base model is not refit afterwards.
6. **Evaluation.** One frozen pass on the evaluation partition after selection. Re-running
   `cli evaluate` records each additional look in `evaluation_uses.json`.
7. **Budget.** Declared per family in `configs/full.yaml` (`tuning.family_trials`), with a per-family
   timeout. Exhaustion is written into the study record, never hidden.
8. **Seeds.** Deployment seed 42 is predeclared; seeds 7/21/42/84/2026 are reported for stability on a
   fixed partition, not used to pick the luckiest test score.

## Model registry

| Family | Library | Notes |
| --- | --- | --- |
| dummy | scikit-learn | majority-class reference |
| logistic_regression | scikit-learn | scaled, L2, optional class weight |
| random_forest | scikit-learn | 200-500 trees, depth/leaf/feature/weight search |
| xgboost | xgboost | `multi:softprob`, hist tree method |
| lightgbm | lightgbm | multiclass, num_leaves/depth/regularisation search |
| svm | scikit-learn | RBF, scaled, Platt probabilities, separate trial budget |
| gradient_boosting | scikit-learn | distinct from the two boosted libraries |
| ann | TensorFlow/Keras | imputer+scaler inside the pipeline, early stopping, ReduceLROnPlateau |

## Phase sequencing actually followed

1. Audit, data contract, leakage guard, frozen splits, DVC.
2. Classical baselines, shared CV, comparison.
3. Controlled ANN experiments (architecture, batch norm, dropout, optimizers, learning curves).
4. Calibration, seed study, champion decision.
5. Explanations (SHAP, permutation importance, local factors).
6. Application (API contract, batch reports, five-screen UI), then frontend evidence.
7. MLOps: bundles, checksums, rollback, drift, tracking, containers, CI.
8. Documentation, ledger, release.

## Known deviations and limits

* Docker images are built and smoke-tested only if the host can complete a build; otherwise the item is
  blocked with the exact command, never claimed.
* A local DVC remote is used; publishing an external remote is out of scope unless the user supplies
  one.
* No hosted deployment is created without explicit authorisation; item 50 is delivered as a deployable
  package plus runbook.
* Frontend browser tests require Playwright browsers; when they are unavailable the item records
  `not-run` evidence rather than a pass.
