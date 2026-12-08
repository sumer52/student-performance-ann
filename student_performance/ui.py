"""Reusable Streamlit presentation helpers (design system for the frontend).

Everything visual lives here: the token stylesheet, the page hero, section
headings, probability/factor meters and the status chips. Pages call these
helpers instead of hand-rolling HTML, so one change restyles every screen.
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from .schema import BY_NAME, FEATURE_NAMES, LABELS

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASS_COLORS = {"Low": "#B45309", "Medium": "#0E7C6B", "High": "#4338CA"}
CLASS_TINTS = {"Low": "#FDF3E7", "Medium": "#E6F3F0", "High": "#EEF0FF"}
GROUP_ORDER = ["Context", "Engagement", "Prior attainment", "Academic", "Wellbeing"]
GROUP_BLURB = {
    "Context": "Stable background information.",
    "Engagement": "Behaviour during the reporting period.",
    "Prior attainment": "Results carried forward from the previous period.",
    "Academic": "Same-period assessment information.",
    "Wellbeing": "Sleep and activity outside study.",
}
GROUP_ICONS = {
    "Context": ":material/badge:",
    "Engagement": ":material/event_available:",
    "Prior attainment": ":material/history_edu:",
    "Academic": ":material/school:",
    "Wellbeing": ":material/bedtime:",
}
SYNTHETIC_SAMPLE = {
    "age": 20, "attendance_pct": 82.0, "study_hours_per_week": 16.0, "previous_score": 68.0,
    "assignment_completion_pct": 88.0, "internal_assessment_score": 71.0,
    "participation_score": 6.5, "sleep_hours_per_day": 7.0,
    "extracurricular_hours_per_week": 4.0, "failed_subjects": 0,
}

STYLE = """
<style>
:root {
  --sp-ink: #0B1520;
  --sp-muted: #5A6B7C;
  --sp-line: #E3E8EF;
  --sp-surface: #FFFFFF;
  --sp-brand: #0E7C6B;
  --sp-brand-soft: #E6F3F0;
  --sp-shadow: 0 1px 2px rgba(15, 23, 42, .04), 0 12px 28px -18px rgba(15, 23, 42, .35);
}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1000px 460px at 6% -14%, rgba(230, 243, 240, .95) 0%, rgba(230, 243, 240, 0) 60%),
    radial-gradient(760px 420px at 104% -10%, rgba(238, 240, 255, .7) 0%, rgba(238, 240, 255, 0) 55%),
    #F7F9FB;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
  background: #FBFCFD;
  border-right: 1px solid var(--sp-line);
}
[data-testid="stSidebar"] h3 { font-size: 1.02rem; letter-spacing: -.01em; }
[data-testid="stSidebarNav"] a {
  border-radius: 10px;
  font-weight: 600;
  padding: .35rem .5rem;
}
[data-testid="stSidebarNav"] a:hover { background: var(--sp-brand-soft); }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1220px; }
h1, h2, h3 { letter-spacing: -.02em; }
h1 { line-height: 1.15; }
p, li { color: #1F2A37; }

/* Sidebar brand --------------------------------------------------------- */
.sp-brand { display: flex; gap: .65rem; align-items: center; margin: .1rem 0 .9rem; }
.sp-brand-mark {
  width: 2.2rem; height: 2.2rem; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, #0E7C6B, #0B6A5C); color: #fff;
  font-weight: 800; font-size: .8rem; letter-spacing: .03em;
  box-shadow: 0 12px 22px -14px rgba(14, 124, 107, .95);
}
.sp-brand strong { display: block; font-size: .95rem; line-height: 1.15; color: var(--sp-ink); }
.sp-brand-sub { font-size: .74rem; color: var(--sp-muted); }
.sp-brand-version { margin-top: .5rem; }

/* Page hero ------------------------------------------------------------- */
.sp-hero { padding: .2rem 0 1.1rem; }
.sp-eyebrow {
  display: inline-flex; align-items: center; gap: .45rem;
  font-size: .74rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase;
  color: #0B5F53; background: var(--sp-brand-soft);
  border: 1px solid rgba(14, 124, 107, .18); border-radius: 999px;
  padding: .28rem .7rem; margin-bottom: .85rem;
}
.sp-hero h1 { margin: 0 0 .55rem; font-weight: 700; }
.sp-sub { color: var(--sp-muted); font-size: 1.02rem; max-width: 62ch; margin: 0 0 1rem; }
.sp-chips { display: flex; flex-wrap: wrap; gap: .5rem; }
.sp-chip {
  display: inline-flex; align-items: center; gap: .45rem;
  background: var(--sp-surface); border: 1px solid var(--sp-line); border-radius: 999px;
  padding: .3rem .7rem; font-size: .78rem; color: var(--sp-muted);
}
.sp-chip strong { color: var(--sp-ink); font-weight: 650; }
.sp-dot { width: .5rem; height: .5rem; border-radius: 999px; display: inline-block; }
.sp-dot-ok { background: #12805C; box-shadow: 0 0 0 3px rgba(18, 128, 92, .14); }
.sp-dot-warn { background: #B45309; box-shadow: 0 0 0 3px rgba(180, 83, 9, .14); }
.sp-dot-bad { background: #B42318; box-shadow: 0 0 0 3px rgba(180, 35, 24, .14); }

/* Metrics as cards ------------------------------------------------------ */
[data-testid="stMetric"] {
  background: var(--sp-surface);
  border: 1px solid var(--sp-line);
  border-radius: 14px;
  padding: .85rem 1rem;
  box-shadow: var(--sp-shadow);
}
[data-testid="stMetricLabel"] p { font-size: .78rem; letter-spacing: .02em; color: var(--sp-muted); }
[data-testid="stMetricValue"] {
  font-variant-numeric: tabular-nums;
  letter-spacing: -.02em;
  font-weight: 650;
  font-size: 1.5rem;
  line-height: 1.25;
}
[data-testid="stMetricValue"] > div { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Inline page links read as secondary buttons --------------------------- */
[data-testid="stPageLink"] a {
  border: 1px solid var(--sp-line); border-radius: 10px; padding: .38rem .8rem;
  background: var(--sp-surface); font-weight: 620; color: var(--sp-brand) !important;
  text-decoration: none !important; box-shadow: var(--sp-shadow);
}
[data-testid="stPageLink"] a:hover { background: var(--sp-brand-soft); }

/* Buttons --------------------------------------------------------------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 10px;
  font-weight: 620;
  transition: transform .12s ease, box-shadow .12s ease, background .12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #0E7C6B 0%, #0B6A5C 100%);
  border: 1px solid #0B6A5C;
  box-shadow: 0 8px 18px -12px rgba(14, 124, 107, .9);
}

/* Probability + factor meters ------------------------------------------- */
.sp-meter { display: grid; gap: .45rem; margin: .2rem 0 .4rem; }
.sp-meter-row { display: grid; grid-template-columns: 5.2rem 1fr 4.2rem; gap: .6rem; align-items: center; font-size: .85rem; }
.sp-meter-name { color: #27364A; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sp-meter-track { display: block; background: #E9EEF4; border-radius: 999px; height: .62rem; overflow: hidden; }
.sp-meter-fill { display: block; height: .62rem; border-radius: 999px; }
.sp-meter-value { text-align: right; font-variant-numeric: tabular-nums; color: #27364A; }
.sp-meter-caption { color: var(--sp-muted); font-size: .78rem; }
.sp-factor-row { display: grid; grid-template-columns: 12rem 1fr 4.5rem; gap: .6rem; align-items: center; font-size: .84rem; margin: .25rem 0; }
.sp-factor-axis { display: block; background: #E9EEF4; border-radius: 999px; height: .55rem; position: relative; }
.sp-factor-axis::after { content: ""; position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: #CBD5E1; }
.sp-factor-bar { display: block; position: absolute; top: 0; bottom: 0; border-radius: 999px; }
.sp-factor-pos { background: #0E7C6B; left: 50%; }
.sp-factor-neg { background: #B45309; right: 50%; }

/* Class badge ----------------------------------------------------------- */
.sp-badge {
  display: inline-flex; align-items: center; gap: .4rem;
  border-radius: 10px; padding: .35rem .7rem; font-weight: 700; font-size: .9rem;
  border: 1px solid var(--sp-line); background: var(--sp-surface);
}
.sp-badge-low { color: #B45309; background: #FDF3E7; border-color: #F3DFC6; }
.sp-badge-medium { color: #0B6A5C; background: #E6F3F0; border-color: #CBE7E1; }
.sp-badge-high { color: #3730A3; background: #EEF0FF; border-color: #D9DDFB; }

/* Captions and inline code: Streamlit dims captions to 60% opacity, which
   drops the text below the 4.5:1 AA ratio; keep them at full opacity. */
[data-testid="stCaptionContainer"] { opacity: 1 !important; }
[data-testid="stCaptionContainer"] p { color: var(--sp-muted) !important; }
code, kbd, pre code { color: #0B4F46 !important; }

/* Pills and tags -------------------------------------------------------- */
[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
  background: var(--sp-brand-soft) !important;
  color: #0B5F53 !important;
  border: 1px solid #CBE7E1;
  border-radius: 8px;
  font-weight: 600;
}
[data-testid="stMultiSelect"] span[data-baseweb="tag"] svg { fill: #0B5F53; }
[data-testid="stRadio"] label { font-weight: 550; }

/* Keyboard focus: Streamlit rings buttons but not inputs or nav links ---- */
input:focus-visible, textarea:focus-visible, select:focus-visible {
  outline: 2px solid var(--sp-brand); outline-offset: 2px;
}
[data-testid="stSidebarNav"] a:focus-visible, [data-testid="stSidebarNav"] a:focus {
  outline: 2px solid var(--sp-brand); outline-offset: 2px; border-radius: 8px;
}
/* The scrollable main region is a tab stop (it scrolls with the arrow keys), so
   it needs a focus ring of its own. */
main:focus-visible, [data-testid="stMain"]:focus-visible {
  outline: 2px solid var(--sp-brand); outline-offset: -2px;
}
/* The default teal ring is invisible on a teal primary button: give it an ink ring. */
[data-testid="stBaseButton-primary"]:focus-visible, [data-testid="stBaseButton-primaryFormSubmit"]:focus-visible {
  outline: 2px solid var(--sp-ink); outline-offset: 3px;
}
[data-testid="stNumberInput"] > div > div:focus-within, .stNumberInput > div > div:focus-within {
  border-color: var(--sp-brand) !important;
  box-shadow: 0 0 0 3px rgba(14, 124, 107, .22);
}

/* Visually hidden live region used to announce results ------------------- */
.sp-live {
  position: absolute; width: 1px; height: 1px; margin: -1px; padding: 0;
  overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; border: 0;
}

/* Tables and downloads -------------------------------------------------- */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--sp-line); }
[data-testid="stVerticalBlockBorderWrapper"] > div > div { border-radius: 14px; }
[data-testid="stAlert"] { border-radius: 12px; }
hr, [data-testid="stDivider"], [data-testid="stHeadingDivider"] {
  border-color: var(--sp-line) !important;
  background: var(--sp-line) !important;
  opacity: .9;
}
[data-testid="stExpander"] { border-radius: 12px; border-color: var(--sp-line); }
footer { visibility: hidden; }
</style>
"""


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


def inject_css() -> None:
    """Apply the token stylesheet once per page render."""
    st.markdown(STYLE, unsafe_allow_html=True)


def notice(text: str, kind: str = "info") -> None:
    getattr(st, kind if kind in {"info", "warning", "error", "success"} else "info")(text)


def _dot_class(mode: str, ready: bool) -> str:
    if mode == "bundle" and ready:
        return "sp-dot-ok"
    if mode in {"missing", "error"} or not ready:
        return "sp-dot-bad"
    return "sp-dot-warn"


def hero(title: str, subtitle: str, *, eyebrow: str = "Educational prototype",
         status: dict | None = None, extra_chips: list[tuple[str, str]] | None = None) -> None:
    """Page hero: eyebrow, single h1, subtitle and a row of provenance chips."""
    chips: list[str] = []
    if status:
        mode = status.get("mode")
        label = {"bundle": "verified bundle", "legacy": "legacy artifact",
                 "missing": "no model", "error": "model error"}.get(mode, mode or "unknown")
        chips.append(
            f"<span class='sp-chip'><span class='sp-dot {_dot_class(str(mode), bool(status.get('ready')))}'></span>"
            f"Status <strong>{label}</strong></span>")
        chips.append(f"<span class='sp-chip'>Model <strong>{status.get('model_version') or 'not released'}</strong></span>")
        chips.append(f"<span class='sp-chip'>Calibration <strong>{status.get('calibration_method') or 'none'}</strong></span>")
        if status.get("schema_version"):
            chips.append(f"<span class='sp-chip'>Schema <strong>{status['schema_version']}</strong></span>")
    for label, value in extra_chips or []:
        chips.append(f"<span class='sp-chip'>{label} <strong>{value}</strong></span>")
    st.markdown(
        f"<section class='sp-hero'>"
        f"<div class='sp-eyebrow'>{eyebrow}</div>"
        f"<h1>{title}</h1>"
        f"<p class='sp-sub'>{subtitle}</p>"
        f"<div class='sp-chips'>{''.join(chips)}</div>"
        f"</section>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str, *, status: dict | None = None) -> None:
    hero(title, subtitle, status=status)


def brand_block(status: dict | None = None, *, subtitle: str = "Explainable prototype") -> None:
    """Sidebar identity block with the serving status beside the model version."""
    st.markdown(
        "<div class='sp-brand'><span class='sp-brand-mark'>SP</span>"
        f"<div><strong>Student performance</strong><span class='sp-brand-sub'>{subtitle}</span></div></div>",
        unsafe_allow_html=True)
    if status:
        mode = str(status.get("mode"))
        dot = _dot_class(mode, bool(status.get("ready")))
        model = status.get("model_version") or "not released"
        st.markdown(
            f"<div class='sp-chips'><span class='sp-chip'><span class='sp-dot {dot}'></span>"
            f"Model <strong>{model}</strong></span></div>",
            unsafe_allow_html=True)


def section(title: str, icon: str = ":material/insights:", caption: str = "") -> None:
    """Section heading with a material icon and a divider.

    The icon goes through Streamlit's own `icon` parameter so the ligature name is
    never part of the heading text a screen reader reads out.
    """
    st.header(title, icon=icon, divider=True)
    if caption:
        st.caption(caption)


def class_badge(label: str) -> str:
    return f"<span class='sp-badge sp-badge-{label.lower()}'>{label}</span>"


def grouped_feature_inputs(values: dict[str, float] | None = None) -> dict[str, float]:
    """Render the guided form in semantic groups; never clamps a submitted value."""
    defaults = dict(values or SYNTHETIC_SAMPLE)
    collected: dict[str, float] = {}
    for group in GROUP_ORDER:
        members = [name for name in FEATURE_NAMES if BY_NAME[name].group == group]
        if not members:
            continue
        st.subheader(group, icon=GROUP_ICONS.get(group, ":material/category:"))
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


def probability_meters(prediction: dict) -> None:
    """Horizontal probability meters; the numbers are also in the accessible label."""
    rows = []
    for label, probability in prediction["probabilities"].items():
        rows.append(
            f"<div class='sp-meter-row'>"
            f"<span class='sp-meter-name'>{label}</span>"
            f"<span class='sp-meter-track'><span class='sp-meter-fill' "
            f"style='width:{probability * 100:.1f}%;background:{class_color(label)}'></span></span>"
            f"<span class='sp-meter-value'>{probability:.1%}</span></div>")
    summary = ", ".join(f"{label} {value:.1%}" for label, value in prediction["probabilities"].items())
    st.markdown(
        f"<div class='sp-meter' role='img' aria-label='Class probabilities: {summary}'>{''.join(rows)}</div>"
        f"<div class='sp-meter-caption'>Calibrated probabilities, rounded to one decimal place.</div>",
        unsafe_allow_html=True)


def probability_block(prediction: dict) -> None:
    st.markdown("#### Class probabilities")
    probability_meters(prediction)
    st.caption("Text alternative: " + ", ".join(f"{label} {value:.1%}"
                                                for label, value in prediction["probabilities"].items()) + ".")


def result_summary(prediction: dict, *, stale: bool = False) -> None:
    if stale:
        st.warning("Inputs changed since this result was generated. Generate a new prediction to refresh it.")
    status = "low confidence" if prediction["uncertainty"]["abstained"] else "confident"
    st.markdown(f"### Predicted category: {prediction['predicted_category']}")
    st.markdown(class_badge(prediction["predicted_category"]), unsafe_allow_html=True)
    with st.container(border=True):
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
    with st.container(border=True):
        probability_block(prediction)


def _factor_axis(factor: dict) -> str:
    magnitude = min(abs(float(factor["contribution"])) / 0.15, 1.0) * 50
    side = "sp-factor-pos" if factor["direction"] == "positive" else "sp-factor-neg"
    return (f"<div class='sp-factor-row'>"
            f"<span class='sp-meter-name'>{factor['label']}</span>"
            f"<span class='sp-factor-axis'><span class='sp-factor-bar {side}' "
            f"style='width:{magnitude:.1f}%'></span></span>"
            f"<span class='sp-meter-value'>{factor['contribution']:+.3f}</span></div>")


def explanation_panel(explanation: dict) -> None:
    if explanation.get("status") != "ok":
        st.info("Explanation unavailable for this request. The prediction above is unaffected.")
        st.caption(explanation.get("reason", ""))
        return
    st.markdown(f"#### Top factors for '{explanation['target_class']}'")
    st.markdown(
        "<div class='sp-meter'>" + "".join(_factor_axis(factor) for factor in explanation["top_factors"]) + "</div>"
        "<div class='sp-meter-caption'>Teal = raises the target-class probability, amber = lowers it. "
        "Bars are scaled to 0.15 probability units.</div>",
        unsafe_allow_html=True)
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


def figure(path: Path | str, caption: str, alt: str | None = None) -> None:
    """Show an evidence figure with the alternative text axe requires.

    `st.image(caption=...)` does not set `alt`, so every figure is rendered with
    an explicit description; the caption stays the visible label.
    """
    st.image(str(path), caption=caption, alt=alt or caption, width="stretch")


def announce(placeholder, text: str) -> None:
    """Write a polite live-region announcement into an `st.empty()` slot.

    The slot is rendered before the form, so on a rerun the same element is
    updated rather than a new hidden node appearing; screen readers announce a
    changed `role="status"` region, not a freshly mounted one.
    """
    placeholder.markdown(
        f"<div class='sp-live' role='status' aria-live='polite' aria-atomic='true'>{escape(text)}</div>",
        unsafe_allow_html=True)


def empty_state(message: str, hint: str = "") -> None:
    st.info(message, icon=":material/info:")
    if hint:
        st.caption(hint)


def download_buttons(report: dict, stem: str) -> None:
    import json as _json

    left, right = st.columns(2)
    left.download_button("Download CSV report", data=report["csv"],
                         file_name=f"{stem}-{report['timestamp_utc'][:10]}.csv", mime="text/csv",
                         width="stretch", icon=":material/download:")
    right.download_button("Download JSON report", data=_json.dumps(
        {key: value for key, value in report.items() if key != "csv"}, indent=2),
        file_name=f"{stem}-{report['timestamp_utc'][:10]}.json", mime="application/json",
        width="stretch", icon=":material/data_object:")
    st.caption(f"Scope: {report['scope']} · {report['record_count']} rows · model {report['model_version']} · "
               f"fields: category, probabilities, confidence, flags, version, timestamp")


def class_color(label: str) -> str:
    return CLASS_COLORS.get(label, "#0E7C6B")
