# Evaluation Report — AI-Based Student Performance Risk Predictor

## Executive summary

- Evaluated a three-class feed-forward ANN and Logistic Regression on the same stratified, untouched test partition of **2,250 students**.
- ANN test accuracy was **70.53%** and macro F1 was **70.72%**. Logistic Regression was **70.67%** accurate with **70.75%** macro F1.
- The baseline led by +0.13 pp in accuracy and +0.03 pp in macro F1; the aggregate results are effectively similar. The ANN is not shown to improve materially on the simpler baseline on this split.
- The ANN's Medium class was hardest: recall 58.43%, versus 77.52% for Low and 76.01% for High.

## Dataset and target

- Source: supplied `month_3_ann_student_performance_dataset_15000.csv`, bundled as `data/student_data.csv`.
- Grain: one row per student; 15,000 rows × 12 columns. `student_id` is a unique identifier and was excluded from model inputs to avoid using identity as a predictor.
- Inputs: ten numeric columns listed below. Target: `performance_category` with supplied labels Low, Medium, and High.
- Missing values: **0** across all columns. Duplicate rows: **0**. Unique student IDs: **15,000**.
- The label counts independently re-read from the raw CSV agree with the pandas profile check.

| Target class | Students | Share |
| --- | ---: | ---: |
| Low | 4,950 | 33.0% |
| Medium | 5,100 | 34.0% |
| High | 4,950 | 33.0% |

Interactive charts: `class_distribution_notion_agent_chart.html` and `model_comparison_notion_agent_chart.html`.

### Input features and observed ranges

| Feature | Observed minimum | Observed maximum |
| --- | ---: | ---: |
| `age` | 17 | 24 |
| `attendance_pct` | 45 | 100 |
| `study_hours_per_week` | 2 | 40 |
| `previous_score` | 25 | 100 |
| `assignment_completion_pct` | 20 | 100 |
| `internal_assessment_score` | 20 | 100 |
| `participation_score` | 1 | 10 |
| `sleep_hours_per_day` | 4 | 10 |
| `extracurricular_hours_per_week` | 0 | 18 |
| `failed_subjects` | 0 | 5 |

The project brief does not provide a data dictionary for score units or a description of how target labels were generated; no additional semantics are assumed. `attendance_pct` and `assignment_completion_pct` are percentages as indicated by their names. Other ranges are observed data bounds, not universally valid limits.

## Method

1. **Split:** random seed 42; stratified 70/15/15 split: 10,500 train, 2,250 validation, 2,250 test.
2. **Preprocessing:** `StandardScaler` fit on train rows only; same scaler reused for validation/test and inference. No missing values required imputation.
3. **Baseline:** Logistic Regression, maximum 2,000 iterations.
4. **ANN:** input dimension 10 → Dense(32, ReLU), Dropout(0.1), Dense(16, ReLU), Dense(3, Softmax). ReLU hidden activations; 3-unit Softmax output. Sparse categorical cross-entropy; Adam (learning rate 0.001); batch size 128; early stopping on validation loss (patience 15), at most 200 epochs.
5. **Selection:** compared four compact hidden-layer/dropout configurations on validation macro F1 (tie-break: validation accuracy). Selected `[32, 16]` hidden units with dropout 0.1. The test partition was not used for this selection.
6. **Evaluation:** accuracy, macro precision/recall/F1 and per-class precision/recall/F1; confusion matrices use actual classes as rows and predicted classes as columns.

## Test results

| Metric | Logistic Regression | ANN | ANN minus baseline |
| --- | ---: | ---: | ---: |
| Accuracy | 70.67% | 70.53% | -0.13 pp |
| Macro precision | 70.76% | 70.81% | +0.05 pp |
| Macro recall | 70.80% | 70.66% | -0.15 pp |
| Macro F1 | 70.75% | 70.72% | -0.03 pp |

### ANN per-class scores

| Actual class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Low | 75.79% | 77.52% | 76.65% | 743 |
| Medium | 57.53% | 58.43% | 57.98% | 765 |
| High | 79.10% | 76.01% | 77.53% | 742 |

### ANN confusion matrix

| Actual \ Predicted | Low | Medium | High |
| --- | ---: | ---: | ---: |
| Low | 576 | 159 | 8 |
| Medium | 177 | 447 | 141 |
| High | 7 | 171 | 564 |

The ANN correctly classified 576 of 743 Low examples, 447 of 765 Medium examples, and 564 of 742 High examples. Medium errors were split across Low (177) and High (141).

## Interpretation and limitations

- Performance is measured against the dataset's supplied labels, not independently verified outcomes. No label-generation process, date window, school context, or prospective evaluation sample was provided.
- Macro averages give each class equal weight; they do not erase the weaker Medium-class recall. Inspect per-class metrics before considering any use.
- The difference between baseline and ANN is small, and the simple baseline is competitive. A more complex model is not automatically better.
- Softmax outputs in the app/API are model scores and **not calibrated probabilities**. Do not communicate a score as a guaranteed chance of an outcome.
- No fairness, subgroup, calibration, temporal, causal, or external validation analysis was performed. Age is among the input features; any real-world evaluation would require explicit policy, fairness, privacy, and human-review safeguards.
- This is an educational prototype only. Do not use as the sole basis for intervention, grading, placement, or other consequential student decisions.

## Reproducibility

- Training entry point: `python train.py`
- Notebook: `notebooks/ann_training.ipynb`
- Model artifacts: `models/student_performance.keras`, `models/scaler.joblib`, `models/metadata.json`
- Machine-readable metrics and provenance: `reports/evidence.json`
- Dataset SHA-256: `58142972568c40817207d13f7c58970de7b6ed6d2e50cc34aaca9ac7799f9074`
