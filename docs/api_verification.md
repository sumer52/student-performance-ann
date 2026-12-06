# API verification

Recorded on 2026-12-06 against a local release bundle, not narrated by hand: every
response below is a copy of the live output of the commands shown.

| Item | Value |
| --- | --- |
| Server | `python -m uvicorn api:app --host 127.0.0.1 --port 8000` |
| Base URL | `http://127.0.0.1:8000` |
| Active bundle | `v2.0.0-full-release` (family `logistic_regression`, calibrated `temperature`) |
| OpenAPI | `Student Performance Predictor API 2.0.0`, paths `/explain`, `/health`, `/predict`, `/predict/batch`, `/predict/batch/csv`, `/ready`, `/schema`, `/version` |
| Dataset | `data/student_data.csv` (15,000 synthetic rows), schema `2.0.0` |

The whole sequence is reproducible with `bash scripts/verify_api.sh` while the server is
running; that script is the source of this page.

## Health, readiness, version

```text
$ curl -fsS http://127.0.0.1:8000/health
{"status":"ok","model":"student_performance_ann","classes":["Low","Medium","High"],
 "mode":"bundle","schema_version":"2.0.0"}                                   HTTP 200

$ curl -fsS http://127.0.0.1:8000/ready
{"ready":true,"mode":"bundle","reason":"active bundle v2.0.0-full-release verified",
 "model_version":"v2.0.0-full-release","calibrated":true,
 "calibration_method":"temperature","schema_version":"2.0.0",
 "classes":["Low","Medium","High"]}                                          HTTP 200

$ curl -fsS http://127.0.0.1:8000/version
same payload as /ready                                                       HTTP 200
```

## Schema and feature ranges

`GET /schema` returns the ten required features with the observed training range
(`min`, `max`, `mean`, `std`) and the domain limits used for validation. First feature:

```json
{"name": "age", "min": 17.0, "max": 24.0, "mean": 20.49, "std": 2.28,
 "domain_min": 10, "domain_max": 100, "unit": "years"}
```

The payload also carries `classes`, the `contract` field list and the note that ranges are
observed training ranges rather than eligibility limits.

## Single prediction

```text
$ curl -fsS -X POST http://127.0.0.1:8000/predict \
    -H 'content-type: application/json' -d @data/example_request.json
{"predicted_category":"Low","confidence":0.8399786430490157,
 "probabilities":{"Low":0.8399786430490157,"Medium":0.1566278940610289,
                  "High":0.003393462889955412},
 "confidence_note":"Calibrated probability, still not a guarantee of an individual student outcome.",
 "calibrated":true,"calibration_method":"temperature",
 "out_of_dataset_range_features":[],
 "uncertainty":{"max_probability":0.8399786430490157,"entropy":0.4561,
                "entropy_normalised":0.4152,"abstained":false,
                "abstain_threshold":0.45,"flags":null,
                "method":"max calibrated probability + predictive entropy; out-of-range features flagged by z-score",
                "not_a_guarantee":true},
 "model_version":"v2.0.0-full-release","schema_version":"2.0.0",
 "explanation_available":true}                                             HTTP 200
```

## Batch (JSON)

```text
$ curl -fsS -X POST http://127.0.0.1:8000/predict/batch \
    -H 'content-type: application/json' -d @/tmp/batch.json
{"count":2,"requested":2,"status":"complete","errors":[],
 "predictions":[{"predicted_category":"Low","confidence":0.8399,...},
                {"predicted_category":"Medium","confidence":0.6109,...}],
 "model_version":"v2.0.0-full-release"}                                     HTTP 200
```

## Batch (CSV body)

A CSV built from the ten required columns is accepted:

```text
$ curl -fsS -X POST 'http://127.0.0.1:8000/predict/batch/csv?partial=false' \
    -H 'content-type: text/csv' --data-binary @/tmp/batch.csv
{"validation":{"rows_received":3,"rows_valid":3,"rows_rejected":0,"status":"complete",
               "correlation_id":"4f3fb7e71a3644a9"},
 "report":{"scope":"uploaded_rows","record_count":3,
           "counts_by_class":{"Low":2,"Medium":0,"High":1}, ...}}             HTTP 200
```

A CSV that carries the label column is refused instead of silently scored:

```text
$ curl -sS -X POST 'http://127.0.0.1:8000/predict/batch/csv?partial=false' \
    -H 'content-type: text/csv' --data-binary @/tmp/batch-with-labels.csv
{"detail":{"code":"invalid_file",
           "message":"unapproved columns: ['student_id', 'performance_category']; allowed optional columns are ['row_id']",
           "issues":[]}}                                                      HTTP 422
```

## Explanation

```text
$ curl -fsS -X POST 'http://127.0.0.1:8000/explain?target_class=Medium' \
    -H 'content-type: application/json' -d @data/example_request.json
{"status":"ok","target_class":"Medium","predicted_class":"Low",
 "probabilities":{"Low":0.8399,"Medium":0.1566,"High":0.0034},
 "top_factors":[
   {"feature":"study_hours_per_week","label":"Study hours per week","unit":"hours/week",
    "contribution":-0.1069,"direction":"negative",
    "plain_language":"study hours per week lowered the estimate of 'Medium'"},
   {"feature":"sleep_hours_per_day","contribution":-0.0518,"direction":"negative",...},
   {"feature":"assignment_completion_pct","contribution":0.0499,"direction":"positive",...},
   {"feature":"participation_score","contribution":-0.0352,...},
   {"feature":"previous_score","contribution":-0.0338,...}],
 "explanation_units":"change in predicted probability for the target class",
 "baseline":"contributions are relative to the explainer background sample, not to zero inputs",
 "caveat":"Associations in this model, not causes of a student's performance.",
 "model_version":"v2.0.0-full-release","prediction":{...}}                   HTTP 200
```

## Validation errors

```text
$ curl -sS -X POST .../predict -d '{"age": -5, ...}'
{"error":"invalid_request","code":"validation_error","request_id":"9ccd0cb50a694896",
 "details":[{"location":"body.age","message":"Input should be greater than or equal to 10",
             "type":"greater_than_equal"}]}                                 HTTP 422

$ curl -sS -X POST .../predict -d '{"attendance_pct": NaN, ...}'
{"error":"invalid_request","code":"validation_error","request_id":"cae93e023f5d4c80",
 "details":[{"location":"body.attendance_pct","message":"Input should be a finite number",
             "type":"finite_number"}]}                                      HTTP 422

$ curl -sS -X POST .../predict -d '{"age": 20, "attendance_pct": 82}'
{"error":"invalid_request","code":"validation_error","request_id":"80f0f9145ca14553",
 "details":[{"location":"body.study_hours_per_week","message":"Field required","type":"missing"},
            ... eight missing fields reported ...]}                         HTTP 422
```

Every response carries an `x-request-id` header, and the server log records the same id with
the route, status and duration.

## What was not verified here

* The `503 model_unavailable` path was exercised by unit tests (`tests/test_api.py`), not by
  stopping the live server in this session.
* No load, concurrency or latency test was run; the API is a demonstration service.
* Origin/CORS: the service sets an allowlist for `SPA_ALLOWED_ORIGINS` (default
  `http://localhost:8501`). CORS is a browser read policy, so a request with a foreign
  `Origin` header is still answered — no origin-based rejection is claimed.
