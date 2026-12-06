"""Streamlit application: Overview · Predict · Batch · Model Insights · About/Data.

Run with: streamlit run app.py
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import streamlit as st

from student_performance import batch as batch_module
from student_performance import ui
from student_performance.schema import BY_NAME, FEATURE_NAMES, LABELS, SCHEMA_VERSION
from student_performance.service import get_service

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_css()


@st.cache_resource(show_spinner=False)
def service():
    return get_service()


def _status() -> dict:
    return service().status()


def _ready() -> bool:
    status = _status()
    if not status["ready"]:
        st.error("No validated model is available, so predictions are disabled.", icon=":material/block:")
        st.caption(status.get("reason", ""))
        st.code("python -m student_performance.cli benchmark --config configs/full.yaml", language="bash")
        return False
    return True


# ---------------------------------------------------------------------- Overview
def page_overview() -> None:
    ui.page_header("Student performance, explained",
                   "An educational prototype that classifies a supplied performance category and shows "
                   "which inputs moved the estimate.", status=_status())
    run = ui.saved_run()
    left, right = st.columns([1.6, 1])
    with left:
        st.markdown(
            "This workspace turns a tabular student dataset into a reviewable experiment: a frozen "
            "evaluation protocol, eight model families compared on identical folds, calibrated "
            "probabilities, SHAP explanations and a release bundle whose checksums are verified before "
            "serving.")
        st.markdown("**What you can do here**")
        st.markdown(
            "- Generate a prediction for one synthetic student profile\n"
            "- Score a CSV batch and download a report\n"
            "- Inspect model comparison, calibration and data quality evidence\n"
            "- Check provenance and the responsible-use limits")
        st.page_link(PAGES["predict"], label="Generate a prediction", icon=":material/bolt:")
    with right:
        ui.section("At a glance", ":material/monitoring:")
        if run["available"]:
            summary = run["evidence"]
            champion = summary.get("champion", "n/a")
            champion_label = next(
                (row["label"] for row in (run.get("comparison") or {}).get("rows", [])
                 if row["family"] == champion), champion)
            st.metric("Champion model", champion_label)
            st.metric("Development CV macro F1", f"{summary.get('cv_macro_f1', float('nan')):.3f}")
            evaluation_f1 = summary.get("evaluation_macro_f1")
            st.metric("Frozen evaluation macro F1",
                      "n/a" if evaluation_f1 is None else f"{evaluation_f1:.3f}")
            st.caption(f"Run `{summary.get('run_id')}` · {summary.get('duration_seconds')}s · "
                       f"profile `{summary.get('profile')}`")
        else:
            ui.empty_state("No completed run found.",
                           "Run the benchmark to create evidence; this screen never invents numbers.")
    st.divider()
    ui.section("Approved dataset", ":material/dataset:")
    quality = (run.get("data_quality") or {}).get("profile", {}) if run["available"] else {}
    cols = st.columns(4)
    cols[0].metric("Rows", f"{quality.get('rows', 0):,}" if quality else "n/a")
    cols[1].metric("Features", len(FEATURE_NAMES))
    cols[2].metric("Classes", len(LABELS))
    cols[3].metric("Split", "70 / 15 / 15")
    st.caption("Labels are supplied with the dataset; their generation method is undocumented. "
               "Predictions describe model output, not a judgement about a student.")
    if quality:
        counts = quality.get("target_counts", {})
        st.dataframe(pd.DataFrame([{"Class": label, "Rows": counts.get(label, 0)} for label in LABELS]),
                     hide_index=True, width="stretch")


# ----------------------------------------------------------------------- Predict
def _current_inputs(values: dict) -> dict:
    return {name: float(values[name]) for name in FEATURE_NAMES}


def page_predict() -> None:
    ui.page_header("Predict", "Enter one student profile, review the class probabilities and inspect the "
                               "factors behind the estimate.", status=_status())
    if not _ready():
        return
    st.caption("All fields are synthetic by default. Nothing you type is stored or sent anywhere except "
               "to the local model.")
    announcer = st.empty()  # polite live region: keyboard users hear the result without moving focus

    initial = st.session_state.get("prediction_inputs")
    values = ui.grouped_feature_inputs(initial)
    current = _current_inputs(values)

    action, sample, reset = st.columns([2, 1, 1])
    generate = action.button("Generate prediction", type="primary", width="stretch",
                             icon=":material/bolt:")
    if sample.button("Load sample profile", width="stretch", icon=":material/person:"):
        for name, value in ui.SYNTHETIC_SAMPLE.items():
            st.session_state[f"feature_{name}"] = float(value)
        st.session_state.pop("prediction", None)
        st.session_state.pop("explanation", None)
        st.rerun()
    if reset.button("Reset form", width="stretch", icon=":material/restart_alt:"):
        for name in FEATURE_NAMES:
            st.session_state.pop(f"feature_{name}", None)
        st.session_state.pop("prediction", None)
        st.session_state.pop("explanation", None)
        st.session_state.pop("prediction_inputs", None)
        st.rerun()

    if generate:
        try:
            with st.spinner("Scoring the profile…"):
                prediction = service().predict(current)
            st.session_state["prediction"] = prediction
            st.session_state["prediction_inputs"] = current
            st.session_state.pop("explanation", None)
        except ValueError as exc:
            st.error(f"That input could not be scored: {exc}", icon=":material/warning:")
            st.caption("Correct the highlighted values and submit again. Valid entries are preserved.")
        except Exception as exc:  # service failure must be actionable, never a traceback
            st.error("The prediction service is temporarily unavailable. Your inputs have been kept.",
                     icon=":material/cloud_off:")
            st.caption(f"Reason: {type(exc).__name__}. Retry when the model status shows 'verified bundle'.")

    prediction = st.session_state.get("prediction")
    if prediction:
        stale = st.session_state.get("prediction_inputs") != current
        st.divider()
        ui.result_summary(prediction, stale=stale)
        if not stale:
            status_word = "low confidence" if prediction["uncertainty"]["abstained"] else "confident"
            ui.announce(announcer, f"Prediction ready: {prediction['predicted_category']}. "
                                   f"Confidence {prediction['confidence']:.1%}, {status_word}. "
                                   "Class probabilities and top factors follow below.")
            if st.button("Explain this prediction", width="content",
                         icon=":material/account_tree:"):
                with st.spinner("Computing SHAP contributions…"):
                    st.session_state["explanation"] = service().explain(current)
            explanation = st.session_state.get("explanation")
            if explanation:
                st.divider()
                ui.explanation_panel(explanation)
                if st.button("Retry explanation", icon=":material/refresh:"):
                    st.session_state["explanation"] = service().explain(current)
                    st.rerun()
    else:
        st.info("Nothing predicted yet. Generate a prediction to see the class probabilities and flags.")


# ------------------------------------------------------------------------- Batch
def _batch_template() -> str:
    header = ",".join(["row_id"] + FEATURE_NAMES)
    values = ",".join(str(ui.SYNTHETIC_SAMPLE[name]) for name in FEATURE_NAMES)
    return f"{header}\nrow-1,{values}\n"


def page_batch() -> None:
    ui.page_header("Batch predictions", "Validate a CSV, review rejected rows, score the valid ones and "
                                        "download a report that matches what you see.", status=_status())
    if not _ready():
        return
    st.download_button("Download CSV template", data=_batch_template(),
                       file_name="student-performance-template.csv", mime="text/csv",
                       icon=":material/description:")
    st.caption("Required columns: " + ", ".join(FEATURE_NAMES) + ". Optional: row_id. "
               "Limits: 5,000 rows, 2 MB, UTF-8. Extra or duplicated columns are rejected.")

    upload = st.file_uploader("Upload a CSV", type=["csv"], accept_multiple_files=False,
                              key="batch_upload")
    if upload is None:
        if st.session_state.get("batch_report"):
            st.info("Previous results are still shown below. Upload a new file to replace them.")
        else:
            st.info("No file selected. Start from the template to keep the column names exact.")
    else:
        payload = upload.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        if st.session_state.get("batch_digest") != digest:
            st.session_state["batch_digest"] = digest
            st.session_state.pop("batch_report", None)
            st.session_state.pop("batch_predictions", None)
            st.session_state.pop("batch_parsed", None)
        if st.session_state.get("batch_parsed") is None:
            try:
                parsed = batch_module.read_batch(payload, max_rows=5000)
                st.session_state["batch_parsed"] = parsed
            except batch_module.BatchError as exc:
                st.error(f"The file was rejected: {exc}", icon=":material/rule:")
                if exc.issues:
                    st.dataframe(pd.DataFrame(exc.issues), hide_index=True, width="stretch")
                st.caption("Fix the rows in the file and upload it again; nothing was processed.")
                return
        parsed = st.session_state["batch_parsed"]
        summary = st.columns(4)
        summary[0].metric("Rows", parsed["rows_received"])
        summary[1].metric("Valid", parsed["rows_valid"])
        summary[2].metric("Rejected", parsed["rows_rejected"])
        summary[3].metric("Status", parsed["status"])
        if parsed["columns_reordered"]:
            st.caption("Column order differs from the template and was mapped by name.")
        preview = pd.DataFrame(parsed["valid_rows"][:10])
        st.markdown("#### Preview (first 10 valid rows)")
        st.dataframe(preview, hide_index=True, width="stretch")
        if st.button("Run batch prediction", type="primary", icon=":material/play_circle:",
                     disabled=st.session_state.get("batch_report") is not None):
            with st.spinner("Scoring rows…"):
                predictions = service().predict_many(parsed["valid_rows"])
                report = batch_module.build_report(
                    parsed["valid_rows"], predictions,
                    model_version=_status()["model_version"], schema_version=SCHEMA_VERSION,
                    scope="all valid rows")
            st.session_state["batch_predictions"] = predictions
            st.session_state["batch_report"] = report
            st.rerun()

    report = st.session_state.get("batch_report")
    if not report:
        return
    st.divider()
    st.markdown(f"### Results · {report['record_count']} rows · model `{report['model_version']}`")
    frame = pd.DataFrame(report["rows"])
    left, right = st.columns([1, 1])
    search = left.text_input("Search rows", placeholder="Filter by class, flag or row number")
    sort_key = right.selectbox("Sort by", ["row", "confidence", "predicted_category"], index=0)
    filtered = frame
    if search:
        mask = frame.astype(str).apply(lambda column: column.str.contains(search, case=False, na=False)).any(axis=1)
        filtered = frame[mask]
    filtered = filtered.sort_values(sort_key, ascending=sort_key == "row")
    page_size = 25
    total_pages = max(1, int(np.ceil(len(filtered) / page_size)))
    page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1) if total_pages > 1 else 1
    start = (int(page) - 1) * page_size
    st.dataframe(filtered.iloc[start:start + page_size], hide_index=True, width="stretch")
    st.caption(f"Showing rows {start + 1}–{min(start + page_size, len(filtered))} of {len(filtered)} "
               f"(filtered from {len(frame)}). Rejected rows are never scored.")
    scope = st.radio("Report scope", ["All valid rows", "Currently filtered rows"], horizontal=True)
    selected = frame if scope == "All valid rows" else filtered
    export = dict(report)
    if scope != "All valid rows":
        export_rows = selected.to_dict(orient="records")
        export = {**report, "scope": f"filtered rows ({len(export_rows)})", "record_count": len(export_rows)}
        export["csv"] = batch_module.build_report(
            [{"row": index} for index in range(len(export_rows))],
            [{"predicted_category": row["predicted_category"], "confidence": row["confidence"],
              "probabilities": {label: row[f"prob_{label.lower()}"] for label in LABELS},
              "uncertainty": {"abstained": bool(row["abstained"])},
              "out_of_dataset_range_features": [value for value in str(row["range_flag"]).split(",") if value]}
             for row in export_rows],
            model_version=report["model_version"], schema_version=report["schema_version"],
            scope=f"filtered rows ({len(export_rows)})")["csv"]
    ui.download_buttons(export, "student-performance-batch")
    st.caption(report["caveat"] + " " + report["retention"])
    if st.button("Clear session", icon=":material/delete_sweep:"):
        for key in ("batch_report", "batch_predictions", "batch_parsed", "batch_digest",
                    "prediction", "prediction_inputs", "explanation"):
            st.session_state.pop(key, None)
        st.rerun()


# ------------------------------------------------------------------- Model insights
def page_insights() -> None:
    ui.page_header("Model insights", "Every number here is read from stored evidence for one completed run.",
                   status=_status())
    run = ui.saved_run()
    if not run["available"]:
        ui.empty_state("No completed run yet.",
                       "Run `python -m student_performance.cli benchmark` and reload this page.")
        return
    comparison = run.get("comparison") or {}
    rows = comparison.get("rows", [])
    evaluation = run.get("evaluation") or {}
    st.caption(f"Run `{run['run'].get('run_id')}` · champion `{run['run'].get('champion')}` · "
               f"model `{run['run'].get('model_version')}`")

    ui.section("Model comparison", ":material/leaderboard:",
               "Development cross-validation: the folds were reused for selection, so these are "
               "selection estimates.")
    if rows:
        families = [row["family"] for row in rows]
        chosen = st.multiselect("Filter families", families, default=families)
        metric = st.selectbox("Sort development table by", ["cv_macro_f1_mean", "cv_accuracy_mean", "cv_log_loss_mean"],
                             format_func=lambda value: value.replace("cv_", "").replace("_", " "))
        table = pd.DataFrame([{
            "Family": row["label"],
            "CV macro F1": round(row["cv_macro_f1_mean"], 3) if row["cv_macro_f1_mean"] is not None else None,
            "SD": round(row["cv_macro_f1_std"], 3) if row["cv_macro_f1_std"] else None,
            "CV accuracy": round(row["cv_accuracy_mean"], 3) if row["cv_accuracy_mean"] is not None else None,
            "CV log loss": round(row["cv_log_loss_mean"], 3) if row["cv_log_loss_mean"] is not None else None,
            "Folds": row["folds"], "Trials": row["trials"], "Selected": row["selected"],
        } for row in rows if row["family"] in chosen])
        sort_column = {"cv_macro_f1_mean": "CV macro F1", "cv_accuracy_mean": "CV accuracy",
                       "cv_log_loss_mean": "CV log loss"}[metric]
        table = table.sort_values(sort_column, ascending=False)
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption("Development cross-validation = selection estimates (folds were reused for selection). "
                   "Frozen evaluation is reported separately below and was not used to choose the model.")
        image = ui.repo_path(f"{run['base']}/figures/model_comparison.png")
        if image.exists():
            ui.figure(image, "Development CV macro F1 with fold standard deviation",
                      alt="Bar chart of development cross-validation macro F1 per model family, with fold "
                          "standard deviation error bars")
            st.caption("Text alternative: " + "; ".join(
                f"{row['label']} {row['cv_macro_f1_mean']:.3f}" for row in rows) + ".")
    else:
        ui.empty_state("No comparison table in this run's evidence.")

    st.divider()
    ui.section("Frozen evaluation", ":material/verified:",
               "One recorded pass on the held-out partition; the model was chosen without it.")
    if evaluation:
        cols = st.columns(4)
        cols[0].metric("Macro F1", f"{evaluation.get('macro_f1', 0):.3f}")
        cols[1].metric("Accuracy", f"{evaluation.get('accuracy', 0):.3f}")
        cols[2].metric("Log loss", f"{evaluation.get('log_loss', 0):.3f}")
        cols[3].metric("Rows", evaluation.get("rows"))
        per_class = pd.DataFrame([{"Class": label, **{key.capitalize(): round(value, 3)
                                                      for key, value in stats.items()}}
                                  for label, stats in evaluation.get("per_class", {}).items()])
        st.dataframe(per_class, hide_index=True, width="stretch")
        confusion = ui.repo_path(f"{run['base']}/figures/evaluation_confusion.png")
        if confusion.exists():
            ui.figure(confusion, "Confusion matrix — frozen evaluation partition",
                      alt="3x3 confusion matrix of true versus predicted class on the frozen evaluation "
                          "partition, counts given in the text alternative below")
            raw = np.array(evaluation["confusion"]["raw"])
            st.caption("Text alternative: " + "; ".join(
                f"true {LABELS[i]} → {LABELS[j]}: {raw[i, j]}" for i in range(3) for j in range(3)) + ".")
        reliability = ui.repo_path(f"{run['base']}/figures/calibration_reliability.png")
        calibration = evaluation.get("calibration", {})
        if reliability.exists():
            st.markdown(f"**Calibration** — `{calibration.get('method')}` · log loss "
                        f"{calibration.get('before_log_loss', float('nan')):.3f} → "
                        f"{calibration.get('after_log_loss', float('nan')):.3f} · ECE "
                        f"{calibration.get('before_ece', float('nan')):.3f} → "
                        f"{calibration.get('after_ece', float('nan')):.3f}")
            ui.figure(reliability, "Reliability plot (before vs after calibration)",
                      alt="Reliability plot comparing predicted probability with observed frequency before "
                          "and after temperature calibration")
        interval = evaluation.get("bootstrap_macro_f1", {})
        st.caption(f"95% bootstrap interval for macro F1: {interval.get('lower', 0):.3f}–"
                   f"{interval.get('upper', 0):.3f} (resampling unit: {interval.get('unit', 'student row')}).")
    else:
        ui.empty_state("This run skipped the evaluation partition.", "Use `cli evaluate --run-id` to score it.")

    st.divider()
    ui.section("Data quality and features", ":material/dataset:")
    profile = (run.get("data_quality") or {}).get("profile", {})
    if profile:
        st.dataframe(pd.DataFrame([{"Feature": name, **{key: stats[key] for key in ("min", "median", "max", "missing")}}
                                   for name, stats in profile.get("feature_summary", {}).items()]),
                     hide_index=True, width="stretch")
        balance = ui.repo_path(f"{run['base']}/figures/class_balance.png")
        if balance.exists():
            ui.figure(balance, "Class balance in the approved dataset",
                      alt="Bar chart of class frequencies in the approved dataset, counts given in the "
                          "table above")
    else:
        ui.empty_state("No data-quality evidence in this run.")
    importance = ui.repo_path(f"{run['base']}/figures/permutation_importance.png")
    if importance.exists():
        ui.figure(importance, "Permutation importance (macro F1, development fold 0, repetitions "
                              "from the run config)",
                  alt="Bar chart of permutation importance per feature measured by macro F1 drop"
                      " on development fold 0")
    shap_image = ui.repo_path(f"{run['base']}/figures/shap_global.png")
    if shap_image.exists():
        ui.figure(shap_image, "Mean |SHAP| per feature per class, in probability units",
                  alt="Grouped bar chart of mean absolute SHAP value per feature for each class, in "
                      "probability units")
    if run.get("ablation"):
        st.markdown("#### Feature engineering ablation")
        st.json(run["ablation"].get("results", {}), expanded=False)


# ------------------------------------------------------------------ About / Data
def page_about() -> None:
    ui.page_header("About the data and model", "Provenance, provenance limits and how to reproduce the run.",
                   status=_status())
    ui.section("Target and prediction time", ":material/target:")
    st.markdown(
        f"The target is `performance_category` with the fixed class order "
        f"**{' · '.join(LABELS)}**. It is treated as nominal: the label order is never used as a numeric "
        "score. The prediction moment is the end of the current reporting period, because "
        "`internal_assessment_score` and assignment completion are same-period measures. This is "
        "retrospective classification, not early warning.")
    ui.section("Dataset", ":material/table_chart:")
    st.markdown(
        "`data/student_data.csv` — 15,000 rows, 10 numeric predictors and one identifier. The raw file is "
        "tracked with DVC and never rewritten by the pipeline. Class counts are approximately balanced. "
        "The label-generation process is not documented in the supplied material, so it must be treated "
        "as unknown; it may be synthetic or rule-based.")
    st.dataframe(pd.DataFrame([{"Feature": name, "Unit": BY_NAME[name].unit, "Group": BY_NAME[name].group,
                                "Domain": f"{BY_NAME[name].minimum:g}–{BY_NAME[name].maximum:g}"}
                               for name in FEATURE_NAMES]), hide_index=True, width="stretch")
    ui.section("Model and release", ":material/deployed_code:")
    status = _status()
    st.json({"model_version": status["model_version"], "mode": status["mode"],
             "calibration": status["calibration_method"], "schema_version": SCHEMA_VERSION,
             "ready": status["ready"]})
    ui.section("Responsible use", ":material/gavel:")
    st.markdown(
        "- This is an educational prototype, not a validated decision system.\n"
        "- Never use it for admissions, streaming, discipline, scholarships or similar decisions.\n"
        "- Probabilities are model outputs; high confidence is not evidence about a person.\n"
        "- Explanations are associations in this model, not causes of a student's performance.\n"
        "- Public demos use synthetic inputs; no student records are stored.")
    ui.section("Reproduce", ":material/terminal:")
    st.code("\n".join([
        "python -m student_performance.cli validate --config configs/full.yaml",
        "python -m student_performance.cli benchmark --config configs/full.yaml",
        "python -m student_performance.cli verify",
        "streamlit run app.py",
        "uvicorn api:app --host 127.0.0.1 --port 8000",
    ]), language="bash")
    run = ui.saved_run()
    if run["available"]:
        ui.section("Evidence files", ":material/folder_open:")
        st.markdown("\n".join([
            f"- Comparison: `{run['base']}/model_comparison.md`",
            f"- Split manifest: `reports/splits/split_manifest.json`",
            f"- Data card: `docs/data_card.md`",
            f"- Model card: `docs/model_card.md`",
            f"- Error analysis: `reports/error_analysis.md`",
            f"- Evaluation: `reports/evaluation_report_v2.md`",
        ]))
    st.caption("API documentation is served at http://127.0.0.1:8000/docs when uvicorn is running.")


PAGES = {
    "overview": st.Page(page_overview, title="Overview", icon=":material/space_dashboard:",
                        url_path="overview", default=True),
    "predict": st.Page(page_predict, title="Predict", icon=":material/bolt:", url_path="predict"),
    "batch": st.Page(page_batch, title="Batch predictions", icon=":material/table_view:",
                     url_path="batch"),
    "insights": st.Page(page_insights, title="Model insights", icon=":material/query_stats:",
                        url_path="insights"),
    "about": st.Page(page_about, title="About / Data", icon=":material/info:", url_path="about"),
}

with st.sidebar:
    status = _status()
    ui.brand_block(status, subtitle="Educational prototype · 3 classes")
    if status["mode"] == "legacy":
        st.warning("Serving the legacy artifact. Run the benchmark to release a calibrated bundle.")
    elif not status["ready"]:
        st.error("Model unavailable")

navigation = st.navigation(list(PAGES.values()), position="sidebar")
navigation.run()
del json
