"""Reusable Streamlit presentation helpers (design system for the frontend)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from .schema import BY_NAME, FEATURE_NAMES, LABELS

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_COLORS = {"Low": "#B45309", "Medium": "#0F766E", "High": "#4338CA"}
GROUP_ORDER = ["Context", "Engagement", "Prior attainment", "Academic", "Wellbeing"]
GROUP_BLURB = {
    "Context": "Stable background information.",
    "Engagement": "Behaviour during the reporting period.",
    "Prior attainment": "Results carried forward from the previous period.",
    "Academic": "Same-period assessment information.",
    "Wellbeing": "Sleep and activity outside study.",
}
SYNTHETIC_SAMPLE = {
    "age": 20, "attendance_pct": 82.0, "study_hours_per_week": 16.0, "previous_score": 68.0,
    "assignment_completion_pct": 88.0, "internal_assessment_score": 71.0,
    "participation_score": 6.5, "sleep_hours_per_day": 7.0,
    "extracurricular_hours_per_week": 4.0, "failed_subjects": 0,
}


def repo_path(relative: str) -> Path:
    return REPO_ROOT / relative


def load_json(relative: str, default: Any = None) -> Any:
    path = repo_path(relative)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def current_run() -> dict | None:
    return load_json("reports/current_run.json")


def run_dir(relative: str) -> Path:
    return repo_path(relative)


def notice(text: str, kind: str = "info") -> None:
    getattr(st, kind if kind in {"info", "warning", "error", "success"} else "info")(text)


def page_header(title: str, subtitle: str, *, status: dict | None = None) -> None:
    st.title(title)
    st.caption(subtitle)
    if status:
        mode = status.get("mode")
        badge = {"bundle": "verified bundle", "legacy": "legacy artifact",
                 "missing": "no model", "error": "model error"}.get(mode, mode)
        calibration = status.get("calibration_method", "none")
        st.markdown(
            f"<div style='display:flex;gap:1rem;flex-wrap:wrap;font-size:.82rem;color:#475569;"
            f"border-bottom:1px solid #E2E8F0;padding-bottom:.6rem;margin-bottom:1rem'>"
            f"<span>Model <strong>{status.get('model_version') or 'not released'}</strong></span>"
            f"<span>Status <strong>{badge}</strong></span>"
            f"<span>Calibration <strong>{calibration}</strong></span>"
            f"<span>Schema <strong>{status.get('schema_version')}</strong></span>"
            f"</div>", unsafe_allow_html=True)


def grouped_feature_inputs(values: dict[str, float] | None = None) -> dict[str, float]:
    """Render the guided form in semantic groups; never clamps a submitted value."""
    defaults = dict(values or SYNTHETIC_SAMPLE)
    collected: dict[str, float] = {}
    for group in GROUP_ORDER:
        members = [name for name in FEATURE_NAMES if BY_NAME[name].group == group]
        if not members:
            continue
        st.markdown(f"#### {group}")
        st.caption(GROUP_BLURB.get(group, ""))
        columns = st.columns(2)
        for index, name in enumerate(members):
            spec = BY_NAME[name]
            column = columns[index % 2]
            collected[name] = column.number_input(
                f"{name.replace('_', ' ').capitalize()} ({spec.unit})",
                min_value=float(spec.minimum), max_value=float(spec.maximum),
                value=float(defaults.get(name, (spec.minimum + spec.maximum) / 2)),
                step=1.0 if spec.integer else 0.1, key=f"feature_{name}", help=spec.help,
                format="%.2f" if not spec.integer else None,
            )
    return collected


def probability_block(prediction: dict) -> None:
    st.markdown("#### Class probabilities")
    rows = []
    for label, probability in prediction["probabilities"].items():
        rows.append({"Class": label, "Probability": f"{probability:.1%}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    frame = pd.DataFrame({"Class": list(prediction["probabilities"]),
                          "Probability": list(prediction["probabilities"].values())})
    st.bar_chart(frame, x="Class", y="Probability", color="Class", height=220)
    st.caption("Text alternative: " + ", ".join(f"{label} {value:.1%}"
                                                for label, value in prediction["probabilities"].items()) + ".")


def result_summary(prediction: dict, *, stale: bool = False) -> None:
    if stale:
        st.warning("Inputs changed since this result was generated. Generate a new prediction to refresh it.")
    status = "low confidence" if prediction["uncertainty"]["abstained"] else "confident"
    st.markdown(f"### Predicted category: {prediction['predicted_category']}")
    left, mid, right = st.columns(3)
    left.metric("Confidence", f"{prediction['confidence']:.1%}")
    mid.metric("Entropy (0-1)", f"{prediction['uncertainty']['entropy_normalised']:.2f}")
    right.metric("Status", status)
    if prediction["uncertainty"]["abstained"]:
        st.warning(f"Confidence is below the frozen abstention threshold "
                   f"({prediction['uncertainty']['abstain_threshold']:.0%}). Treat this as ambiguous rather "
                   "than a decision.")
    if prediction["out_of_dataset_range_features"]:
        st.warning("Inputs outside the training range: "
                   + ", ".join(prediction["out_of_dataset_range_features"])
                   + ". The model is extrapolating.")
    st.caption(f"{prediction['confidence_note']} · model {prediction['model_version']} · "
               f"calibration: {prediction['calibration_method']}")
    probability_block(prediction)


def explanation_panel(explanation: dict) -> None:
    if explanation.get("status") != "ok":
        st.info("Explanation unavailable for this request. The prediction above is unaffected.")
        st.caption(explanation.get("reason", ""))
        return
    st.markdown(f"#### Top factors for '{explanation['target_class']}'")
    table = pd.DataFrame([{
        "Feature": factor["label"],
        "Direction": factor["direction"],
        "Change (probability)": f"{factor['contribution']:+.3f}",
        "Unit": factor["unit"],
    } for factor in explanation["top_factors"]])
    st.dataframe(table, hide_index=True, width="stretch")
    for factor in explanation["top_factors"]:
        st.write(f"- {factor['plain_language']} ({factor['contribution']:+.3f} probability)")
    st.caption(f"{explanation['baseline']}. {explanation['caveat']}")


def saved_run() -> dict:
    run = current_run()
    if not run:
        return {"available": False}
    base = f"reports/{run['path']}"
    return {
        "available": True, "run": run,
        "evidence": load_json(f"{base}/run_summary.json", {}),
        "comparison": load_json(f"{base}/model_comparison.json", {}),
        "evaluation": load_json(f"{base}/evaluation.json", {}),
        "data_quality": load_json(f"{base}/data_audit.json", {}),
        "ablation": load_json(f"{base}/features_ablation.json", {}),
        "seeds": load_json(f"{base}/seeds.json", {}),
        "ann": load_json(f"{base}/ann_experiments.json", {}),
        "explanation": load_json(f"{base}/explanation_summary.json", {}),
        "base": base,
    }


def empty_state(message: str, hint: str = "") -> None:
    st.info(message)
    if hint:
        st.caption(hint)


def download_buttons(report: dict, stem: str) -> None:
    import json as _json

    left, right = st.columns(2)
    left.download_button("Download CSV report", data=report["csv"],
                         file_name=f"{stem}-{report['timestamp_utc'][:10]}.csv", mime="text/csv",
                         width="stretch")
    right.download_button("Download JSON report", data=_json.dumps(
        {key: value for key, value in report.items() if key != "csv"}, indent=2),
        file_name=f"{stem}-{report['timestamp_utc'][:10]}.json", mime="application/json",
        width="stretch")
    st.caption(f"Scope: {report['scope']} · {report['record_count']} rows · model {report['model_version']} · "
               f"fields: category, probabilities, confidence, flags, version, timestamp")


def class_color(label: str) -> str:
    return CLASS_COLORS.get(label, "#0F766E")
