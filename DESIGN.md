# Frontend design

Audience: a project evaluator or learner inspecting the prototype. The interface leads with the
prediction task, then its evidence, then provenance. It never presents a class as a judgement about a
person and never shows a number that is not read from stored evidence.

Stack: the existing Streamlit application, extended with `st.navigation` pages and a shared helper
module (`student_performance/ui.py`). No separate React client was introduced; Streamlit's supported
theming and widgets cover the requirements, and the framework limitation is recorded below.

## Navigation and information architecture

| Screen | Purpose | Primary action |
| --- | --- | --- |
| Overview (default) | Purpose, approved dataset summary, run status, link to evidence | Go to Predict |
| Predict | Guided single-profile form, result, explanation | Generate prediction |
| Batch predictions | Template, upload, validation, results, scoped download | Run batch prediction |
| Model insights | Comparison, evaluation, calibration, data quality, feature effects | Filter/sort evidence |
| About / Data | Target meaning, provenance, responsible use, reproduce commands | Read limitations |

`Overview` is the default route (served at `/` and `/overview`); the other screens are addressable at
`/predict`, `/batch`, `/insights` and `/about`. Streamlit registers the default page only at the root,
so `Predict` cannot also be the default without losing its own path — the working links were preferred
over the original plan and the order in the sidebar is unchanged. The sidebar shows the active model
version, serving mode and calibration status on every screen, so uncertainty and provenance stay beside
results instead of being buried in an About page. Browser back and forward move between pages, and
session state survives navigation because it lives in `st.session_state`.

## Typography and spacing

* One sans-serif family (Streamlit default UI stack), 16px body baseline, four heading levels.
* Type scale: 28 / 22 / 18 / 16 / 13 px. Sentence case headings.
* Spacing scale: 4, 8, 12, 16, 24, 32 px. Content is bounded by `layout="wide"` with two-column
  forms; long tables scroll inside their own container.
* Numbers use tabular alignment in dataframes; percentages show one decimal place.

## Colour tokens

| Token | Value | Use |
| --- | --- | --- |
| Ink | `#0F172A` | Primary text |
| Muted | `#475569` | Secondary text, captions |
| Border | `#E2E8F0` | Dividers, table rules |
| Surface | `#FFFFFF` | Cards, dataframe background |
| Canvas | `#F8FAFC` | Page background |
| Action | `#0F766E` (teal) | Primary buttons, focus, sequence charts |
| Low | `#B45309` (amber) | Class Low |
| Medium | `#0F766E` (teal) | Class Medium |
| High | `#4338CA` (indigo) | Class High |
| Alert | `#B91C1C` | Errors, drift alerts |

Class colour is always paired with the class label, in text, legend and table. Colour is never the only
encoding.

## Components

* **Form section**: heading, one-line caption explaining availability, two-column inputs with unit in
  the label and a help tooltip for the definition.
* **Result summary**: predicted label as heading, then confidence, entropy and status metrics, then the
  probability table (text alternative) and a labelled bar chart.
* **Notice**: Streamlit `st.info` / `st.warning` / `st.error` with a next action in the text. Errors keep
  valid inputs and never show a traceback.
* **Data table**: `st.dataframe`, hidden index, no colour-only meaning, caption naming partition and
  sample size.
* **Empty state**: describes what is missing and the exact command that produces it.
* **Chart conventions**: single teal sequential for magnitude, class colours for classes, no dual axes,
  direct value labels, caption stating partition, sample size and units.

## States

Initial (empty prompt), submitting (spinner with a bounded label), success, stale (inputs changed after
a result), invalid input (field message, values preserved), unavailable model (disabled actions plus the
command that restores it), explanation unavailable (prediction preserved, explicit status), batch
rejected (row-level reasons, nothing processed), partial batch (only with an explicit mode), timeout or
service error (retry action, no duplicate submission).

## Responsive behaviour

Streamlit stacks columns below ~640px, so the form, result and explanation fall into reading order on
phones. Tables scroll horizontally inside their container rather than forcing page-level overflow.
Charts use container width instead of fixed pixel sizes. The sidebar collapses on narrow viewports.
Targets: 44px minimum touch height for primary actions; 200% zoom must not clip primary actions.

## Accessibility targets (WCAG 2.2 AA)

Semantic page titles and heading levels; persistent input labels with units; keyboard-reachable
controls in reading order; visible focus from the theme; text alternatives under every chart; error
messages that name the field and keep the valid values; reduced motion respected (Streamlit's default
transitions only). Contrast: Ink on Canvas 15.5:1, Muted on Canvas 7.4:1, white on Action 5.1:1. These
ratios are calculated from the hex tokens; a full audit of the rendered app is listed as remaining work
rather than claimed.

## Framework limitations recorded

* Streamlit does not expose per-widget ARIA overrides; labels and help text are used instead.
* There is no client-side router with typed parameters; page state is in `st.session_state`, which
  resets on a hard reload (documented in the runbook).
* Route changes re-run the script; inference is cached in a `st.cache_resource` service so navigation
  does not reload the model.
* Dark mode is not provided as a separate theme: a single light theme is applied through
  `.streamlit/config.toml` to avoid a half-themed chart palette. `base = "light"` is explicit.

## Screen inventory and evidence

`docs/screenshots/` holds the captured screens (Overview, Predict result, Explanation, Batch, Model
insights, About). Each capture names the viewport and the model version visible in the header. Charts
are regenerated by the pipeline; none are hand-drawn.

Before/after: the pre-upgrade application was a single centered form with a prediction button and a
progress bar per class (`app.py` at commit `356e8a4`). It had no navigation, batch path, explanation
panel, provenance panel or evidence screens. The redesign is documented here and the screenshots show
the new screens; a pre-upgrade screenshot was not captured before the rewrite, which is recorded as a
gap rather than reconstructed.
