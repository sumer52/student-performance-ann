# API examples

Base URL for local runs: `http://127.0.0.1:8000`. Interactive docs: `/docs`, schema: `/openapi.json`.
Limits: 500 rows per JSON batch, 5,000 rows / 2 MB per CSV upload. Class order is always
`Low, Medium, High`; probabilities are calibrated model outputs unless `/version` reports
`calibration_method: none`.

## Health, readiness, version

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready      # 503 when no verified bundle can be served
curl -fsS http://127.0.0.1:8000/version
curl -fsS http://127.0.0.1:8000/schema
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready
```

## Single prediction

```bash
curl -fsS -X POST http://127.0.0.1:8000/predict \
  -H 'content-type: application/json' \
  -d @data/example_request.json
```

```powershell
$body = Get-Content data/example_request.json -Raw
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict `
  -ContentType 'application/json' -Body $body
```

```python
import httpx

payload = {
    "age": 20, "attendance_pct": 82.0, "study_hours_per_week": 16.0, "previous_score": 68.0,
    "assignment_completion_pct": 88.0, "internal_assessment_score": 71.0,
    "participation_score": 6.5, "sleep_hours_per_day": 7.0,
    "extracurricular_hours_per_week": 4.0, "failed_subjects": 0,
}
response = httpx.post("http://127.0.0.1:8000/predict", json=payload, timeout=30)
response.raise_for_status()
print(response.json()["predicted_category"], response.json()["probabilities"])
```

Response (truncated, values from the release artifact):

```json
{
  "predicted_category": "Medium",
  "confidence": 0.41,
  "probabilities": {"Low": 0.33, "Medium": 0.41, "High": 0.26},
  "calibrated": true,
  "calibration_method": "temperature",
  "out_of_dataset_range_features": [],
  "uncertainty": {"max_probability": 0.41, "entropy": 1.08, "entropy_normalised": 0.98,
                  "abstained": true, "abstain_threshold": 0.45, "flags": null},
  "model_version": "v2.0.0-…",
  "schema_version": "2.0.0",
  "explanation_available": true
}
```

The numbers above are illustrative; use the live response.

## Batch (JSON)

```bash
curl -fsS -X POST http://127.0.0.1:8000/predict/batch \
  -H 'content-type: application/json' \
  -d '{"rows": [<student object>], "partial": false}'
```

## Batch (CSV body)

```bash
curl -fsS -X POST 'http://127.0.0.1:8000/predict/batch/csv?partial=false' \
  -H 'content-type: text/csv' --data-binary @batch.csv
```

## Explanation

```bash
curl -fsS -X POST 'http://127.0.0.1:8000/explain?target_class=Medium' \
  -H 'content-type: application/json' \
  -d @data/example_request.json
```

If the explainer cannot run, the response has `status: explanation_unavailable` and still contains a
valid prediction.

## Errors

All errors are JSON with a stable shape and a request id (`x-request-id` response header):

| Status | Code | When |
| --- | --- | --- |
| 422 | `invalid_features` / `invalid_row` / `invalid_file` | impossible value, missing/extra field, non-finite number, unapproved CSV column |
| 422 | FastAPI validation envelope | type errors caught by the schema before the route |
| 503 | `model_unavailable` | no verified bundle, corrupt checksum, model still loading |
| 500 | `internal_error` | unexpected failure; details stay in the server log |

Values outside the training range are accepted and flagged in `out_of_dataset_range_features`; only
domain-impossible values are rejected.
