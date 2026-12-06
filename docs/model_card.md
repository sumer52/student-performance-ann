# Model card — v2.0.0-full-release

**Family.** Logistic Regression (`logistic_regression`)
**Selected on.** highest development CV macro F1; ties resolved by simplicity then runtime
**Calibration.** temperature — [{"method": "identity", "mean_dev_log_loss": 0.6513374959944473, "folds": [0.628834914588516, 0.6654733838677603, 0.6502094357605149, 0.6637420027414607, 0.6484277430139845]}, {"method": "temperature", "mean_dev_log_loss": 0.6508857815068317, "folds": [0.6283301615897894, 0.6651125183137915, 0.6500926483955793, 0.6625872302039119, 0.6483063490310872]}]
**Training rows.** 10500 (development partition only)

## Development evidence

| Metric | Cross-validated (development) |
| --- | --- |
| Macro F1 | 0.694 ± 0.008 |
| Accuracy | 0.692 ± 0.007 |
| Log loss | 0.651 |

Repeated-seed summary (fixed partition, 5 seeds):
macro F1 0.687 ± 0.000.

## Frozen evaluation

| Metric | Value |
|---|---|
| Macro F1 | 0.680 |
| Accuracy | 0.677 |
| Log loss | 0.677 |
| Multiclass Brier | 0.414 |
| ECE | 0.026 |
| Rows | 2250 |


## Intended use

Educational prototype: exploring how tabular features relate to a supplied performance
category. Not for admissions, streaming, discipline, scholarship or any consequential
student decision.

## Limitations

* Metrics describe agreement with supplied labels, not causal student outcomes.
* Calibration was fitted on a separate 15% partition; the score remains a model output.
* Explanations are SHAP associations in probability units, not causes.
* The evaluation partition is frozen but the dataset itself was inspected during development.
