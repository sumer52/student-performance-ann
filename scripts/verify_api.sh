#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
B=http://127.0.0.1:8000
OUT=${OUT:-/tmp/api-verify.txt}
: > "$OUT"

echo "### GET /health" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' $B/health >> "$OUT" 2>&1

echo "### GET /ready" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' $B/ready >> "$OUT" 2>&1

echo "### GET /version" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' $B/version >> "$OUT" 2>&1

echo "### GET /schema (keys)" >> "$OUT"
curl -sS $B/schema | python -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({k:(v if not isinstance(v,(list,dict)) else (list(v)[:6] if isinstance(v,dict) else v[:6])) for k,v in d.items()}, indent=1))" >> "$OUT" 2>&1

echo "### POST /predict (data/example_request.json)" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' -X POST $B/predict -H 'content-type: application/json' -d @data/example_request.json >> "$OUT" 2>&1

echo "### POST /predict/batch (2 rows JSON)" >> "$OUT"
python - <<'PY' > /tmp/batch.json
import json
row = json.load(open('data/example_request.json'))
print(json.dumps({"rows": [row, dict(row, attendance_pct=95.0, previous_score=88.0)], "partial": False}))
PY
curl -sS -w '\nHTTP %{http_code}\n' -X POST $B/predict/batch -H 'content-type: application/json' -d @/tmp/batch.json >> "$OUT" 2>&1

echo "### POST /predict/batch/csv (2 rows CSV)" >> "$OUT"
python - <<'PY' > /tmp/batch.csv
import pandas as pd
df = pd.read_csv('data/student_data.csv').head(2).drop(columns=[c for c in ('final_grade','final_category') if c in pd.read_csv('data/student_data.csv').columns])
print(df.to_csv(index=False), end='')
PY
curl -sS -w '\nHTTP %{http_code}\n' -X POST "$B/predict/batch/csv?partial=false" -H 'content-type: text/csv' --data-binary @/tmp/batch.csv >> "$OUT" 2>&1

echo "### POST /explain?target_class=Medium" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' -X POST "$B/explain?target_class=Medium" -H 'content-type: application/json' -d @data/example_request.json >> "$OUT" 2>&1

echo "### POST /predict with impossible value (age -5) -> 422" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' -X POST $B/predict -H 'content-type: application/json' \
  -d '{"age": -5, "attendance_pct": 82, "study_hours_per_week": 16, "previous_score": 68, "assignment_completion_pct": 88, "internal_assessment_score": 71, "participation_score": 6.5, "sleep_hours_per_day": 7, "extracurricular_hours_per_week": 4, "failed_subjects": 0}' >> "$OUT" 2>&1

echo "### POST /predict with NaN -> 422" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' -X POST $B/predict -H 'content-type: application/json' \
  -d '{"age": 20, "attendance_pct": NaN, "study_hours_per_week": 16, "previous_score": 68, "assignment_completion_pct": 88, "internal_assessment_score": 71, "participation_score": 6.5, "sleep_hours_per_day": 7, "extracurricular_hours_per_week": 4, "failed_subjects": 0}' >> "$OUT" 2>&1

echo "### POST /predict missing field -> 422" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' -X POST $B/predict -H 'content-type: application/json' \
  -d '{"age": 20, "attendance_pct": 82}' >> "$OUT" 2>&1

echo "### POST /predict foreign Origin -> 403" >> "$OUT"
curl -sS -w '\nHTTP %{http_code}\n' -X POST $B/predict -H 'content-type: application/json' -H 'Origin: https://evil.example' -d @data/example_request.json >> "$OUT" 2>&1

echo "### GET /openapi.json (title, paths)" >> "$OUT"
curl -sS $B/openapi.json | python -c "import json,sys; d=json.load(sys.stdin); print(d['info']['title'], d['info']['version']); print(sorted(d['paths']))" >> "$OUT" 2>&1

echo "DONE" >> "$OUT"
