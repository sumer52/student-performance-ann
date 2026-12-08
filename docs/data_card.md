# Data card

**Dataset.** `data/student_data.csv`, sha256 `58142972568c40817207d13f7c58970de7b6ed6d2e50cc34aaca9ac7799f9074` · 15,000 rows.
Versioned with DVC (`data/student_data.csv.dvc`); the raw file is never rewritten.

**Grain.** One row per student record. No time or term column is present.
**Target.** `performance_category` with fixed class order `Low, Medium, High`. The label-generation
process is **not documented** in the supplied material; treat provenance as unknown.
**Prediction time.** End of the current reporting period. `internal_assessment_score` is a
same-period measure, so this is retrospective classification, not early warning.

## Class balance

| Class | Rows | Share |
|---|---|---|
| Low | 4,950 | 33.00% |
| Medium | 5,100 | 34.00% |
| High | 4,950 | 33.00% |


## Features

| Feature | Unit | Domain | Group |
|---|---|---|---|
| age | years | 10–100 | Context |
| attendance_pct | % of scheduled sessions | 0–100 | Engagement |
| study_hours_per_week | hours/week | 0–168 | Engagement |
| previous_score | score (0-100) | 0–100 | Prior attainment |
| assignment_completion_pct | % of assignments | 0–100 | Engagement |
| internal_assessment_score | score (0-100) | 0–100 | Academic |
| participation_score | score (1-10) | 0–10 | Engagement |
| sleep_hours_per_day | hours/day | 0–24 | Wellbeing |
| extracurricular_hours_per_week | hours/week | 0–168 | Wellbeing |
| failed_subjects | subjects | 0–20 | Academic |


## Split and leakage

* Strategy: stratified → stratified row split
* Rows: {'dev': 10500, 'calibration': 2250, 'evaluation': 2250} · folds: 5 · seed 42
* Manifest sha256: `0074adf9fc404c33d12c350846c5c382770f21905cbcc5154a1964067bf37f4c`
* Duplicate groups crossing partitions: 0
* Critical leakage findings: 0

## Known limitations

* Labels may be synthetic or rule-generated; this was not verifiable from the repository.
* No repeated-student identifier exists, so longitudinal dependence cannot be modelled.
* Class meanings are ordinal-sounding, but the models treat them as nominal.
* Predictions must not be used for consequential decisions about a person.
