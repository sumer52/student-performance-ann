# Evaluation report (v2)

Partition: frozen `evaluation` rows (2250).
Model: `v2.0.0-full-release` · family `logistic_regression`
Split manifest: `0074adf9fc404c33d12c350846c5c382770f21905cbcc5154a1964067bf37f4c`

| Metric | Value |
|---|---|
| Macro F1 | 0.680 |
| Accuracy | 0.677 |
| Log loss | 0.677 |
| ECE | 0.026 |
| 95% bootstrap interval (macro F1) | 0.661 – 0.699 |


## Per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Low | 0.767 | 0.709 | 0.737 | 742 |
| Medium | 0.537 | 0.574 | 0.555 | 765 |
| High | 0.747 | 0.751 | 0.749 | 743 |


## Legacy ANN reference

Historical artifact; its training split may overlap this evaluation partition.
| Metric | Legacy ANN |
|---|---|
| Macro F1 | 0.686 |
| Accuracy | 0.682 |


> The legacy artifact may have seen some of these rows during its historical training split.
> Its numbers are context, not a clean comparison.

## Calibration

Before → after log loss: 0.677 →
0.677. ECE
0.026 →
0.026.
