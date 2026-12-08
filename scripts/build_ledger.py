"""Generate docs/upgrade_status.csv (the 65-row ledger).

Run from the repository root:  python scripts/build_ledger.py
Statuses are edited here so the ledger stays consistent with the evidence on disk.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "upgrade_status.csv"
RUN = "reports/runs/full-release"

V = "python -m student_performance.cli validate --config configs/full.yaml"
B = "python -m student_performance.cli benchmark --config configs/full.yaml"
P = "python -m pytest -q"
S = "python -m student_performance.cli verify"

ROWS: list[tuple[str, str, str, str, str, str, str]] = [
    ("01", "Automated dataset validation", "passed",
     "student_performance/schema.py;student_performance/data.py",
     V, f"{RUN}/data_quality.json;tests/test_schema.py", ""),
    ("02", "Missing-value detection and handling", "passed",
     "student_performance/data.py;student_performance/models.py",
     "python -m pytest tests/test_leakage.py::test_imputation_statistics_ignore_holdout -q",
     f"{RUN}/data_audit.json;models/v2.0.0-full-release/imputer.json", ""),
    ("03", "Duplicate-record detection", "passed",
     "student_performance/data.py;student_performance/splits.py",
     "python -m pytest tests/test_splits.py -q", f"{RUN}/data_audit.json", ""),
    ("04", "Outlier detection (IQR + Isolation Forest)", "passed",
     "student_performance/data.py", V, f"{RUN}/data_audit.json", ""),
    ("05", "Feature distribution analysis", "passed",
     "student_performance/data.py;student_performance/reporting.py", V,
     f"{RUN}/data_audit.json;{RUN}/figures/class_balance.png", ""),
    ("06", "Class imbalance analysis", "passed", "student_performance/data.py", V,
     f"{RUN}/data_audit.json;{RUN}/figures/class_balance.png", ""),
    ("07", "Correlation heatmaps", "passed",
     "student_performance/data.py;student_performance/reporting.py", V,
     f"{RUN}/correlations.json;{RUN}/figures/correlation_pearson.png", ""),
    ("08", "Data leakage detection", "passed",
     "student_performance/data.py;tests/test_leakage.py", P,
     f"{RUN}/leakage.json;docs/data_card.md", ""),
    ("09", "Feature engineering with ablation", "passed",
     "student_performance/features.py", B,
     f"{RUN}/features_ablation.json;reports/feature_engineering.md", ""),
    ("10", "Dataset versioning with DVC", "passed",
     "dvc.yaml;data/student_data.csv.dvc;.dvc/config", "git clone && dvc pull",
     "data/student_data.csv.dvc;dvc.yaml;.dvc-remote",
     "A fresh clone of the branch restored data/student_data.csv with sha256 "
     "58142972568c40817207d13f7c58970de7b6ed6d2e50cc34aaca9ac7799f9074 from the committed local remote. "
     "No external DVC destination was provided, so the remote lives in the repository."),
    ("11", "Random Forest classifier", "passed",
     "student_performance/models.py", B, f"{RUN}/metrics/cv_random_forest.json;{RUN}/tuning/random_forest.json", ""),
    ("12", "XGBoost classifier", "passed",
     "student_performance/models.py", B, f"{RUN}/metrics/cv_xgboost.json;{RUN}/tuning/xgboost.json", ""),
    ("13", "LightGBM classifier", "passed",
     "student_performance/models.py", B, f"{RUN}/metrics/cv_lightgbm.json;{RUN}/tuning/lightgbm.json", ""),
    ("14", "Support Vector Machine", "passed",
     "student_performance/models.py", B, f"{RUN}/metrics/cv_svm.json;{RUN}/tuning/svm.json",
     "scikit-learn 1.9 deprecates SVC(probability=True) in favour of CalibratedClassifierCV; "
     "migration path documented, current run works."),
    ("15", "Gradient Boosting classifier", "passed",
     "student_performance/models.py", B,
     f"{RUN}/metrics/cv_gradient_boosting.json;{RUN}/tuning/gradient_boosting.json", ""),
    ("16", "Hyperparameter tuning with Optuna", "passed",
     "student_performance/tuning.py", B, f"{RUN}/tuning",
     "Per-family trial budgets and timeouts are declared in configs/full.yaml; exhaustion is recorded."),
    ("17", "Stratified cross-validation", "passed",
     "student_performance/cv.py;student_performance/splits.py",
     "python -m pytest tests/test_splits.py -q", f"{RUN}/metrics/cv_logistic_regression.json", ""),
    ("18", "Model comparison on macro F1", "passed",
     "student_performance/pipeline.py", B,
     f"{RUN}/model_comparison.json;reports/model_comparison.md", ""),
    ("19", "Confusion matrices and per-class metrics", "passed",
     "student_performance/evaluation.py", B,
     f"{RUN}/evaluation.json;{RUN}/figures/evaluation_confusion.png", ""),
    ("20", "Error analysis on incorrect predictions", "passed",
     "student_performance/pipeline.py", B, "reports/error_analysis.md", ""),
    ("21", "ANN architecture experiments", "passed",
     "student_performance/models.py;student_performance/pipeline.py", B,
     f"{RUN}/ann_experiments.json", "Single development fold; differences below fold noise are not interpretable."),
    ("22", "Batch normalisation ablation", "passed",
     "student_performance/models.py", B, f"{RUN}/ann_experiments.json", ""),
    ("23", "Dropout ablation", "passed",
     "student_performance/models.py", B, f"{RUN}/ann_experiments.json", ""),
    ("24", "EarlyStopping and learning-rate schedule", "passed",
     "student_performance/models.py", B, f"{RUN}/ann_experiments.json", ""),
    ("25", "Adam / SGD / RMSprop comparison", "passed",
     "student_performance/models.py", B,
     f"{RUN}/ann_experiments.json;reports/ann_analysis.md", ""),
    ("26", "Training and validation learning curves", "passed",
     "student_performance/pipeline.py;student_performance/reporting.py", B,
     f"{RUN}/figures/ann_learning_curves.png", ""),
    ("27", "Overfitting and underfitting analysis", "passed",
     "student_performance/pipeline.py", B, "reports/ann_analysis.md", ""),
    ("28", "Probability calibration", "passed",
     "student_performance/calibration.py", B,
     f"{RUN}/calibration.json;{RUN}/figures/calibration_reliability.png", ""),
    ("29", "Multiple-seed experiments", "passed",
     "student_performance/pipeline.py", B, f"{RUN}/seeds.json", ""),
    ("30", "ANN versus strongest classical baseline", "passed",
     "student_performance/pipeline.py", B, "reports/model_comparison.md;reports/evaluation_report_v2.md", ""),
    ("31", "SHAP explanations", "passed",
     "student_performance/explain.py", B,
     f"{RUN}/explanation_summary.json;{RUN}/figures/shap_global.png", ""),
    ("32", "Permutation feature importance", "passed",
     "student_performance/explain.py", B,
     f"{RUN}/permutation_importance.json;{RUN}/figures/permutation_importance.png", ""),
    ("33", "Explain individual predictions", "passed",
     "student_performance/service.py;student_performance/api.py;app.py",
     "python -m pytest tests/test_api.py -q", "docs/api_examples.md", ""),
    ("34", "Top influencing factors", "passed",
     "student_performance/explain.py;student_performance/ui.py", B,
     f"{RUN}/explanation_summary.json;docs/screenshots/03-explanation.png", ""),
    ("35", "Confidence and uncertainty indicators", "passed",
     "student_performance/service.py;student_performance/ui.py",
     "python -m pytest tests/test_api.py -q", "docs/api_examples.md", ""),
    ("36", "Interactive Streamlit analytics", "passed",
     "app.py;student_performance/ui.py", "streamlit run app.py",
     "docs/screenshots/02-predict-result.png;docs/screenshots/04-insights.png", ""),
    ("37", "CSV batch prediction", "passed",
     "student_performance/batch.py;app.py", "python -m pytest tests/test_batch.py -q",
     "docs/screenshots/04-batch-rejected.png", ""),
    ("38", "Downloadable prediction reports", "passed",
     "student_performance/batch.py", "python -m pytest tests/test_batch.py -q",
     "docs/screenshots/05-batch-results.png", ""),
    ("39", "FastAPI validation and error handling", "passed",
     "student_performance/api.py;student_performance/schema.py",
     "python -m pytest tests/test_api.py -q", "docs/api_examples.md", ""),
    ("40", "API documentation and example requests", "passed",
     "docs/api_examples.md;student_performance/api.py",
     "uvicorn api:app --host 127.0.0.1 --port 8000",
     "docs/api_examples.md;docs/api_verification.md", ""),
    ("41", "MLflow experiment tracking", "passed",
     "student_performance/pipeline.py", B, f"{RUN}/tracking.json",
     "Tracking URI is a local SQLite file (reports/mlflow.db, not committed)."),
    ("42", "Model versioning and artifact metadata", "passed",
     "student_performance/bundle.py;models/active.json",
     "python -m student_performance.cli verify",
     "models/v2.0.0-full-release/manifest.json;tests/test_bundle.py", ""),
    ("43", "Docker containerisation", "in_progress",
     "Dockerfile.api;Dockerfile.ui;docker-compose.yml;.dockerignore",
     "docker compose build && docker compose up -d", "docs/ci_status.md;docker-compose.yml",
     "The API image builds on the CI runner (run 47697584623, job 'Container build (API)'). "
     "Starting the stack was not possible here: the Docker Desktop engine is not running "
     "(HTTP 500 on /_ping). Start Docker Desktop, run `docker compose build && docker compose up -d`, "
     "then `curl http://127.0.0.1:8000/ready`."),
    ("44", "GitHub Actions testing", "passed",
     ".github/workflows/tests.yml;.github/workflows/benchmark.yml", "gh run view 47697584623",
     "docs/ci_status.md;.github/workflows/tests.yml", ""),
    ("45", "Data and prediction drift monitoring", "passed",
     "student_performance/monitoring.py",
     "python -m student_performance.cli monitor --window data/student_data.csv",
     f"{RUN}/monitoring_scenarios.json;reports/drift_monitoring.md", ""),
    ("46", "Unit, integration and API tests", "passed",
     "tests/", P, "docs/test_report.txt", ""),
    ("47", "Structured logging and health checks", "passed",
     "student_performance/api.py;student_performance/config.py",
     "python -m pytest tests/test_api.py -q", "docs/api_examples.md", ""),
    ("48", "Reproducible commands and configuration", "passed",
     "configs/full.yaml;configs/smoke.yaml;pyproject.toml;requirements.txt",
     "python -m student_performance.cli benchmark --config configs/smoke.yaml",
     f"{RUN}/evidence.json;docs/runbook.md", ""),
    ("49", "README, architecture, results and limitations", "passed",
     "README.md;docs/model_card.md;docs/data_card.md", "Manual review of rendered README", "README.md", ""),
    ("50", "Live demo and documented API endpoint", "blocked",
     "docs/runbook.md;Dockerfile.api;Dockerfile.ui", "docker compose up -d", "docs/runbook.md",
     "No hosting destination was authorised or provided, so no live URL exists. The release bundle, "
     "containers and runbook are ready; deploying requires an approved host."),
    ("51", "Frontend audit and reusable design system", "in_progress",
     "DESIGN.md;student_performance/ui.py;.streamlit/config.toml", "streamlit run app.py",
     "DESIGN.md;docs/screenshots/01-overview.png",
     "Design system and after screenshots exist; a pre-upgrade screenshot was not captured before the "
     "rewrite, so the before/after pair is incomplete."),
    ("52", "Navigation and information architecture", "passed",
     "app.py", "python -m pytest e2e -m browser -q", "docs/screenshots/01-overview.png", ""),
    ("53", "Responsive layouts", "passed", "app.py;student_performance/ui.py",
     "python -m pytest e2e -m browser -q", "docs/screenshots/06-predict-phone-360.png", ""),
    ("54", "Accessible interaction and content", "passed",
     "app.py;student_performance/ui.py;DESIGN.md;e2e/test_accessibility.py",
     "python -m pytest e2e/test_accessibility.py -m browser -q",
     "docs/accessibility_audit.json",
     "axe-core 4.10.2 audited the overview, predict form, prediction result, explanation, insights and "
     "about screens against the WCAG 2.0-2.2 A/AA tags on Chromium and Firefox: zero violations, raw "
     "output in the evidence file. The audit fixed an eyebrow at 3.2:1, caption inline code dimmed to "
     "3.2:1 by Streamlit's 60% caption opacity, and six evidence images without alt text. "
     "test_keyboard_only_prediction completes the predict form with Tab/ArrowUp/Enter only, asserting "
     "document-order focus with a visible indicator on every stop and a live-region announcement of the "
     "result; it added the input, sidebar, main-region and primary-button focus rings. A screen-reader "
     "session is still outstanding."),
    ("55", "Guided prediction form", "passed", "app.py;student_performance/ui.py",
     "python -m pytest e2e -m browser -q", "docs/screenshots/02-predict-result.png", ""),
    ("56", "Prediction result presentation", "passed", "student_performance/ui.py",
     "python -m pytest e2e -m browser -q", "docs/screenshots/02-predict-result.png", ""),
    ("57", "Interactive explanation panel", "passed", "student_performance/ui.py",
     "python -m pytest e2e -m browser -q", "docs/screenshots/03-explanation.png", ""),
    ("58", "Model comparison and data-quality screens", "passed", "app.py",
     "python -m pytest e2e -m browser -q", "docs/screenshots/04-insights.png", ""),
    ("59", "Batch upload and review workflow", "passed", "app.py;student_performance/batch.py",
     "python -m pytest e2e -m browser -q", "docs/screenshots/05-batch-results.png", ""),
    ("60", "Report downloads and session privacy", "passed", "app.py;student_performance/batch.py",
     "python -m pytest tests/test_batch.py -q", "docs/screenshots/05-batch-results.png", ""),
    ("61", "Loading, empty, error and recovery states", "passed", "app.py;student_performance/ui.py",
     "python -m pytest tests/test_ui_contract.py -q", "docs/screenshots/04-batch-rejected.png", ""),
    ("62", "Shared backend contract and request state", "passed",
     "student_performance/service.py;app.py;student_performance/api.py",
     "python -m pytest tests/test_pipeline_e2e.py -q", "docs/screenshots/02-predict-result.png", ""),
    ("63", "Measured frontend performance", "passed", "scripts/measure_frontend.py;e2e/test_app.py",
     "python scripts/measure_frontend.py --url http://127.0.0.1:8520", "docs/frontend_performance.md", ""),
    ("64", "Visual polish, themes and purposeful motion", "passed",
     ".streamlit/config.toml;student_performance/ui.py;DESIGN.md", "streamlit run app.py",
     "DESIGN.md;docs/screenshots/01-overview.png", ""),
    ("65", "Frontend browser tests and release evidence", "passed",
     "e2e/test_app.py;e2e/README.md", "SPA_BROWSER=firefox python -m pytest e2e -m browser -q",
     "docs/frontend_validation.md;docs/screenshots/firefox/01-overview.png", ""),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "title", "status", "implementation_paths", "validation_command",
                         "evidence_path", "blocker"])
        writer.writerows(ROWS)
    print(f"wrote {OUT} with {len(ROWS)} rows")


if __name__ == "__main__":
    main()
