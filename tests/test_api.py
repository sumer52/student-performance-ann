import json

import pytest
from fastapi.testclient import TestClient

from student_performance.api import app
from student_performance.schema import FEATURE_NAMES, LABELS

client = TestClient(app)


def _payload(feature_row) -> dict:
    return dict(feature_row)


def test_health_and_readiness(feature_row):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    ready = client.get("/ready")
    assert ready.status_code in {200, 503}
    if ready.status_code == 200:
        assert ready.json()["ready"] is True
        assert ready.json()["model_version"]


def test_schema_contract(feature_row):
    response = client.get("/schema")
    assert response.status_code == 200
    payload = response.json()
    assert [item["name"] for item in payload["features"]] == FEATURE_NAMES
    assert payload["classes"] == LABELS
    assert payload["contract"]["id_column"]["accepted"] is False


def test_predict_returns_documented_fields(feature_row):
    if client.get("/ready").status_code != 200:
        pytest.skip("no model available in this environment")
    response = client.post("/predict", json=_payload(feature_row))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["predicted_category"] in LABELS
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
    assert body["confidence"] == pytest.approx(max(body["probabilities"].values()))
    assert body["uncertainty"]["max_probability"] == pytest.approx(body["confidence"])
    assert body["model_version"]
    assert response.headers.get("x-request-id")


def test_extra_field_is_rejected(feature_row):
    response = client.post("/predict", json={**_payload(feature_row), "student_id": "STU1"})
    assert response.status_code == 422


def test_missing_field_is_rejected(feature_row):
    payload = _payload(feature_row)
    payload.pop(FEATURE_NAMES[2])
    assert client.post("/predict", json=payload).status_code == 422


def test_impossible_values_are_rejected(feature_row):
    assert client.post("/predict", json={**_payload(feature_row), "attendance_pct": 151}).status_code == 422
    assert client.post("/predict", json={**_payload(feature_row), "failed_subjects": -2}).status_code == 422


def test_booleans_and_strings_are_rejected(feature_row):
    assert client.post("/predict", json={**_payload(feature_row), "age": True}).status_code == 422
    assert client.post("/predict", json={**_payload(feature_row), "age": "twenty"}).status_code == 422


def test_non_finite_json_is_rejected(feature_row):
    payload = _payload(feature_row)
    raw = json.dumps(payload).replace(f'"age": {payload["age"]}', '"age": NaN')
    response = client.post("/predict", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_batch_endpoint_limits_and_partial(feature_row):
    if client.get("/ready").status_code != 200:
        pytest.skip("no model available")
    response = client.post("/predict/batch", json={"rows": [_payload(feature_row)] * 3})
    assert response.status_code == 200
    assert response.json()["count"] == 3
    too_many = client.post("/predict/batch", json={"rows": [_payload(feature_row)] * 501})
    assert too_many.status_code == 422


def test_csv_batch_endpoint(feature_row, dataset):
    if client.get("/ready").status_code != 200:
        pytest.skip("no model available")
    header = ",".join(FEATURE_NAMES)
    row = ",".join(str(float(feature_row[name])) for name in FEATURE_NAMES)
    response = client.post("/predict/batch/csv", content=f"{header}\n{row}\n".encode(),
                           headers={"content-type": "text/csv"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["validation"]["rows_valid"] == 1
    assert body["report"]["record_count"] == 1
    bad = client.post("/predict/batch/csv", content=b"age,attendance\n1,2\n",
                      headers={"content-type": "text/csv"})
    assert bad.status_code == 422


def test_unknown_route_returns_404():
    assert client.get("/nope").status_code == 404


def test_version_and_uncertainty_contract(feature_row):
    version = client.get("/version")
    assert version.status_code == 200
    payload = version.json()
    assert set(payload) >= {"ready", "mode", "model_version", "calibrated", "calibration_method"}
    if not payload["ready"]:
        pytest.skip("no model available in this environment")
    body = client.post("/predict", json=_payload(feature_row)).json()
    uncertainty = body["uncertainty"]
    assert 0.0 <= uncertainty["max_probability"] <= 1.0
    assert 0.0 <= uncertainty["entropy_normalised"] <= 1.0 + 1e-9
    assert isinstance(uncertainty["abstained"], bool)
    assert uncertainty["abstain_threshold"] > 0
    assert body["calibrated"] == payload["calibrated"]


def test_explain_falls_back_without_breaking_prediction(feature_row):
    if client.get("/ready").status_code != 200:
        pytest.skip("no model available")
    response = client.post("/explain", json=_payload(feature_row))
    assert response.status_code == 200
    body = response.json()
    if body.get("status") == "ok":
        assert len(body["top_factors"]) >= 3
        assert body["prediction"]["predicted_category"] in LABELS
    else:
        assert body["status"] == "explanation_unavailable"
        assert body["prediction"]["predicted_category"] in LABELS
