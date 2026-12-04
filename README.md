# Student Performance ANN — Month 3 Project

[![Tests](https://github.com/sumer52/student-performance-ann/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sumer52/student-performance-ann/actions/workflows/tests.yml)

A complete beginner-to-intermediate educational project that predicts one of three dataset-provided labels (`Low`, `Medium`, `High`) from student academic and behavioral features. It includes a reproducible training pipeline, executed Jupyter notebook, saved TensorFlow/Keras model, baseline comparison, evaluation report, Streamlit interface, and FastAPI endpoint.

> **Responsible-use notice:** This is a classroom prototype, not a validated student-risk assessment system. It learns the labels in the supplied file; label provenance, real-world outcomes, calibration, fairness, and prospective performance have not been established. Do not use it as the sole basis for decisions about students.

## At a glance

| | |
| --- | --- |
| **Task** | Three-class classification of a supplied performance label (`Low` / `Medium` / `High`) |
| **Data** | 15,000 student records × 12 columns; `student_id` excluded, 10 numeric features used |
| **Model** | Feed-forward ANN 10 → Dense(32) → Dropout(0.1) → Dense(16) → Dense(3, Softmax), on StandardScaler-scaled inputs |
| **Baseline** | Logistic Regression on the same split and preprocessing |
| **Held-out test** | 2,250 rows — **70.53%** accuracy, **70.72%** macro F1 |
| **Interfaces** | Streamlit UI (`app.py`) and FastAPI service (`api.py`) |
| **Tests / CI** | 5 unittest cases, run on GitHub Actions (Python 3.13) |
| **Reproducible** | `python train.py` rebuilds model, scaler, metadata and evidence from the bundled CSV |

## Quick start

The trained model is bundled, so you can run the app without retraining.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

streamlit run app.py             # interactive UI
# or: uvicorn api:app --reload   # API docs at http://127.0.0.1:8000/docs
```

Full details, including retraining from scratch, are in [Setup](#setup).

## Project contents

```text
student-performance-ann/
├── app.py                               # Streamlit prediction UI
├── api.py                               # FastAPI /predict, /health, /schema
├── inference.py                         # Shared model loading and validation
├── train.py                             # Reproducible training/evaluation pipeline
├── requirements.txt
├── data/
│   ├── student_data.csv                 # Supplied dataset (15,000 rows)
│   ├── example_request.json             # Example API request
│   └── example_response.json            # Example model output (uncalibrated)
├── docs/Month_3_Project_Question_ANN_Student_Performance.pdf
├── models/
│   ├── student_performance.keras        # Trained Keras ANN
│   ├── scaler.joblib                    # Training-fitted StandardScaler
│   └── metadata.json                    # Input order, labels, observed bounds
├── notebooks/ann_training.ipynb         # Executed end-to-end learning notebook
├── reports/
│   ├── evaluation_report.md
│   ├── evidence.json
│   ├── class_distribution_notion_agent_chart.html
│   └── model_comparison_notion_agent_chart.html
├── tests/test_predictor.py
└── DEMO.md                              # Short presentation script
```

## Dataset and target

The file has **15,000 records and 12 columns**. `performance_category` is the target. `student_id` is used only as a unique record identifier and is excluded. The model uses these ten numeric features:

`age, attendance_pct, study_hours_per_week, previous_score, assignment_completion_pct, internal_assessment_score, participation_score, sleep_hours_per_day, extracurricular_hours_per_week, failed_subjects`

The data contains 0 missing values and 0 duplicate rows. The supplied target distribution is: Low 4,950, Medium 5,100, High 4,950. Full data profile and methodology are in `reports/evaluation_report.md` and `reports/evidence.json`.

## Model and evaluation

- Train/validation/test: **70/15/15**, stratified, random seed 42.
- Preprocessing: StandardScaler fit on training data only; saved and reused for inference.
- Baseline: Logistic Regression.
- ANN: 10 inputs → Dense(32, ReLU), Dropout(0.1), Dense(16, ReLU), Dense(3, Softmax); ReLU hidden layers, Softmax output for the ordered labels Low/Medium/High.
- Training: Adam, sparse categorical cross-entropy, batch size 128, early stopping, maximum 200 epochs. A small architecture sweep is selected using validation macro-F1, then test metrics are reported once.
- Evaluation: accuracy, macro precision/recall/F1, per-class scores, and confusion matrix. Results are in `reports/evaluation_report.md`.

## Results

Both models were evaluated once on the same untouched 2,250-row test partition.

| Metric | Logistic Regression | ANN |
| --- | ---: | ---: |
| Accuracy | 70.67% | 70.53% |
| Macro precision | 70.76% | 70.81% |
| Macro recall | 70.80% | 70.66% |
| Macro F1 | 70.75% | 70.72% |

The two models perform within 0.2 pp of each other, so the ANN is **not** shown to beat the simpler baseline on this split. `Medium` is the hardest class (ANN recall 58.43%, versus 77.52% for `Low` and 76.01% for `High`); errors split between the neighbouring classes rather than the extremes. Per-class scores, the confusion matrix and full methodology are in [`reports/evaluation_report.md`](reports/evaluation_report.md), with machine-readable metrics in `reports/evidence.json`.

> These numbers describe agreement with the dataset's supplied labels, not validated real-world student outcomes. Softmax outputs are uncalibrated scores.

## Setup

Python **3.10–3.13** is recommended. TensorFlow CPU is sufficient; no GPU is required.

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The trained model is bundled; you can run the UI/API without retraining. To reproduce training from the included CSV:

```bash
python train.py
```

The script rewrites the model, scaler, metadata, and `reports/evidence.json`.

## Prediction application

```bash
streamlit run app.py
```

Enter all ten numeric inputs. The interface shows the predicted category and three Softmax scores. The default inputs are medians from the supplied data. Inputs are bounded in the UI to the observed dataset ranges; those are data bounds, not universal student-data limits.

## API

Start the service:

```bash
uvicorn api:app --reload
```

Interactive API docs are at `http://127.0.0.1:8000/docs`.

- `GET /health` — service/model status
- `GET /schema` — input feature names and observed data ranges
- `POST /predict` — prediction JSON

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data @data/example_request.json
```

Response includes `predicted_category`, `confidence`, all class `probabilities`, and any `out_of_dataset_range_features`. The confidence is not calibrated. Values outside the supplied dataset's observed bounds are accepted by the API but flagged; extrapolation can be unreliable. Missing, extra, nonnumeric, or non-finite inputs are rejected.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Neural-network concepts

A dense neuron computes a weighted sum plus bias; ReLU introduces nonlinearity. During **forward propagation**, feature values pass through two hidden layers and a three-unit Softmax layer. Sparse categorical cross-entropy measures the error relative to the true class. **Backpropagation** applies the chain rule to calculate gradients; Adam uses those gradients to update weights and biases. The saved scaler and model reproduce the same transformation and inference path without retraining.

See `DEMO.md` for a short presentation walkthrough and `reports/evaluation_report.md` for results, caveats, and the confusion matrix.
