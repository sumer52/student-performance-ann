# Feature engineering

| Feature | Formula | Rationale |
|---|---|---|
| study_attendance_interaction | `min(study_hours_per_week, 40) / 40 * attendance_pct / 100` | Study time only helps if classes are attended; a bounded interaction of the two engagement measures. |
| preparation_consistency | `assignment_completion_pct / 100 * previous_score / 100` | Sustained assignment completion applied to prior attainment; a proxy for steady preparation. |
| rest_deficit | `(7.5 - sleep_hours_per_day) / 7.5  (clipped to -1..1)` | Deviation from a commonly cited 7.5-hour sleep midpoint; handles the zero denominator explicitly. |


## Ablation on identical development folds

{
  "protocol": "identical development folds, default parameters, 5-fold CV",
  "candidates": [
    {
      "name": "study_attendance_interaction",
      "formula": "min(study_hours_per_week, 40) / 40 * attendance_pct / 100",
      "rationale": "Study time only helps if classes are attended; a bounded interaction of the two engagement measures.",
      "availability": "both inputs are known before the reporting period ends",
      "unit": "index 0-1"
    },
    {
      "name": "preparation_consistency",
      "formula": "assignment_completion_pct / 100 * previous_score / 100",
      "rationale": "Sustained assignment completion applied to prior attainment; a proxy for steady preparation.",
      "availability": "prior-period score and current completion are available at prediction time",
      "unit": "index 0-1"
    },
    {
      "name": "rest_deficit",
      "formula": "(7.5 - sleep_hours_per_day) / 7.5  (clipped to -1..1)",
      "rationale": "Deviation from a commonly cited 7.5-hour sleep midpoint; handles the zero denominator explicitly.",
      "availability": "self-reported at prediction time",
      "unit": "index -1..1"
    }
  ],
  "results": {
    "logistic_regression": {
      "original_inputs": {
        "macro_f1_mean": 0.6939734730388847,
        "macro_f1_std": 0.007765540328468716,
        "log_loss_mean": 0.6510570562709156
      },
      "engineered": {
        "macro_f1_mean": 0.6942536605217968,
        "macro_f1_std": 0.007936957546669218,
        "log_loss_mean": 0.6513486015173464
      },
      "delta_macro_f1": 0.000280187482912142,
      "decision": "retained on development evidence"
    },
    "random_forest": {
      "original_inputs": {
        "macro_f1_mean": 0.6741638756812234,
        "macro_f1_std": 0.011588497269204606,
        "log_loss_mean": 0.7205043648325137
      },
      "engineered": {
        "macro_f1_mean": 0.6721040316884691,
        "macro_f1_std": 0.009457454252285028,
        "log_loss_mean": 0.7122266420584092
      },
      "delta_macro_f1": -0.0020598439927542733,
      "decision": "kept as an explicit non-performance option; ablation recorded"
    }
  },
  "note": "Unsuccessful ablations are kept so the decision is reviewable."
}
