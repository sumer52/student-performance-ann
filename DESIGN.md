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

* One family throughout: `Inter` with `Segoe UI` / `system-ui` fallbacks, set in `.streamlit/config.toml`
  (`font`, `headingFont`). Body baseline 16 px.
* Heading scale from the theme: `h1` 2.25 rem / 700, `h2` 1.6 rem / 700, `h3` 1.2 rem / 600
  (`headingFontSizes`, `headingFontWeights`). Sentence case headings; only the page hero is large.
* Controls inherit a 0.85 rem corner radius (`baseRadius`); cards and meters round further (12–16 px).
* Spacing scale: 4, 8, 12, 16, 24, 32 px. Content is bounded by `layout="wide"` with two-column forms;
  long tables scroll inside their own container.
* Numbers use tabular figures (`font-variant-numeric: tabular-nums`) in metrics and meters; percentages
  show one decimal place.

## Colour tokens

Declared once in `.streamlit/config.toml` (theme) and once as CSS variables in `student_performance/ui.py`
so widgets and custom HTML agree:

| Token | Value | Use |
| --- | --- | --- |
| Ink (`--sp-ink`) | `#0B1520` | Primary text, headings |
| Muted (`--sp-muted`) | `#5A6B7C` | Secondary text, captions |
| Border (`--sp-line`) | `#E3E8EF` | Dividers, table rules, card outlines |
| Surface (`--sp-surface`) | `#FFFFFF` | Cards, dataframes, sidebar |
| Canvas | `#F7F9FB` over two soft radial washes | Page background |
| Brand (`--sp-brand`) | `#0E7C6B` (teal) | Primary buttons, icons, active nav, links |
| Brand soft (`--sp-brand-soft`) | `#E6F3F0` | Chips, selected nav, tag fill |
| Low | `#B45309` (amber) | Class Low, meter fill, badge |
| Medium | `#0E7C6B` (teal) | Class Medium, meter fill, badge |
| High | `#4338CA` (indigo) | Class High, meter fill, badge |
| Alert | `#B91C1C` | Errors, drift alerts |

Class colour is always paired with the class label, in text, legend and table. Colour is never the only
encoding. The class hues match the figures produced by `student_performance/reporting.py`, so a chart in
the interface and the same chart in a report agree.

## Iconography

* One icon set: **Material Symbols**, rendered through Streamlit's own `icon=` parameters
  (`st.Page`, `st.button`, `st.header`, `st.subheader`, `st.link_button`) with `:material/name:` shorthand.
  No emoji and no image icons in the application chrome.
* Chosen glyphs: `space_dashboard` Overview, `bolt` Predict, `table_view` Batch, `model_training`
  Insights, `info` About; `badge` / `event_available` / `history_edu` / `school` / `bedtime` for the five
  form groups; `bar_chart`, `verified`, `dataset`, `science`, `insights`, `leaderboard` for section
  headings; `download`, `upload_file`, `check_circle`, `error` on actions and alerts.
* Icons are decorative: every one sits next to its text label, Streamlit marks the glyph
  `aria-hidden`, and the icon name never becomes the accessible name of a control.

## Components

All of these live in `student_performance/ui.py`; a page calls the helper rather than writing HTML.

* **Hero** (`ui.hero`): optional eyebrow badge, `<h1>`, one-sentence subtitle, then status chips
  (`Status`, `Model`, `Calibration`, `Schema`) read from the verified manifest. Used once per screen.
* **Section heading** (`ui.section`): `st.header(..., icon=..., divider=True)` plus an optional caption,
  so sections are real headings in the accessibility tree and are separated by a hairline rule.
* **Metric card**: `st.metric` inside a bordered container, value font locked to 1.5 rem with ellipsis so a
  long label such as `Logistic Regression` never breaks the grid.
* **Probability meters** (`ui.probability_meters`): label, track, class-coloured fill and the percentage on
  the right, as one `role="img"` block with an explicit text alternative below it. Replaces a chart for
  three classes — lighter to render and readable at any width.
* **Factor bars** (`ui.factor_bars`): a zero-centred axis per factor, teal for support and amber for
  opposition, signed value on the right, with the caveat that these are associations, not causes.
* **Class badge** (`ui.class_badge`): the predicted class as a coloured pill next to its name.
* **Sidebar brand block** (`ui.brand_block`): product mark, name, one-line description and the served
  model chip, so provenance is visible on every screen.
* **Form section**: heading + icon, one-line caption explaining availability, two-column inputs with the
  unit in the label and a help tooltip for the definition.
* **Result summary**: predicted label as heading plus badge, then confidence, entropy and status metrics,
  then the probability meters with their text alternative.
* **Notice**: Streamlit `st.info` / `st.warning` / `st.error` carrying a material icon and a next action in
  the text. Errors keep valid inputs and never show a traceback.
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
At 360 px the sidebar becomes an overlay; the phone journey collapses it before measuring
`documentElement.scrollWidth`, so the check measures the page and not the nav drawer.
Charts use container width instead of fixed pixel sizes. The sidebar collapses on narrow viewports.
Targets: 44px minimum touch height for primary actions; 200% zoom must not clip primary actions.

## Accessibility targets (WCAG 2.2 AA)

Semantic page titles and heading levels; persistent input labels with units; keyboard-reachable
controls in reading order; a visible focus ring on every stop; text alternatives under every chart;
error messages that name the field and keep the valid values; reduced motion respected (Streamlit's
default transitions only).

Focus is explicit rather than inherited: inputs, the sidebar navigation and the scrollable main region
get a 2 px teal outline (the main region inset, since it is the scroll container), and the primary
button — where Streamlit's teal ring vanished against the teal fill — gets an ink outline with a 3 px
offset. `07-keyboard-focus.png` shows the primary button focused after a keyboard-only pass.

Contrast of the rendered tokens, calculated from the hex values: ink on canvas 17.4:1, muted on canvas
5.2:1, white on brand 5.1:1, eyebrow text 6.6:1, inline code 8.6:1, class badges 4.6–8.8:1.

**Audited, not assumed.** `e2e/test_accessibility.py` runs axe-core 4.10.2 with the WCAG 2.0/2.1/2.2
A and AA tags over the overview, predict form, prediction result, explanation, insights and about
screens; the run is green on Chromium and Firefox with zero violations, and the raw findings are kept
in `docs/accessibility_audit.json` and `docs/accessibility_audit-firefox.json`. The audit found and
fixed three real defects: caption text was dimmed to 60 % opacity by Streamlit's default (below the
4.5:1 ratio for small text), the eyebrow pill used brand teal on its own tint (3.2:1), and the six
evidence figures had no `alt` text.

**Keyboard journey.** `test_keyboard_only_prediction` completes the predict form with Tab, ArrowUp and
Enter only: it asserts every field is reached once in document order with a visible focus indicator,
that the edits commit, and that Enter produces a result announced through a `role="status"` live region
(`ui.announce()`, written into an `st.empty()` slot so the same node is updated on rerun rather than a
hidden node being mounted). That journey is what added the focus rings above; it runs on Chromium and
Firefox. axe covers machine-checkable rules only, and no screen-reader session has been run — both
limits are recorded in `docs/frontend_validation.md`.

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
