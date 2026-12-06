"""FastAPI application: typed single/batch prediction, explanations and readiness."""
from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response

from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from . import batch as batch_module
from .config import configure_logging, get_logger
from .schema import BY_NAME, FEATURE_NAMES, LABELS, SCHEMA_VERSION
from .service import PredictionService, ServiceUnavailable, get_service

LOGGER = get_logger("student_performance.api")
configure_logging()

app = FastAPI(
    title="Student Performance Predictor API",
    version="2.0.0",
    description=(
        "Educational prototype for three-class student-performance classification. "
        "Synthetic examples only; not for decisions about people."),
)
_allowed = [origin.strip() for origin in os.environ.get("SPA_ALLOWED_ORIGINS", "").split(",") if origin.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_allowed or ["http://localhost:8501"],
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["content-type"])


class StudentFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    age: float = Field(ge=10, le=100, description="Age in years")
    attendance_pct: float = Field(ge=0, le=100, description="Attendance percent")
    study_hours_per_week: float = Field(ge=0, le=168, description="Study hours per week")
    previous_score: float = Field(ge=0, le=100, description="Previous assessment score")
    assignment_completion_pct: float = Field(ge=0, le=100, description="Assignment completion percent")
    internal_assessment_score: float = Field(ge=0, le=100, description="Internal assessment score")
    participation_score: float = Field(ge=0, le=10, description="Participation score (1-10)")
    sleep_hours_per_day: float = Field(ge=0, le=24, description="Sleep hours per day")
    extracurricular_hours_per_week: float = Field(ge=0, le=168, description="Extracurricular hours per week")
    failed_subjects: float = Field(ge=0, le=20, description="Number of failed subjects")

    @field_validator("*")
    @classmethod
    def _not_boolean(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("boolean values are not accepted for numeric features")
        return value


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: list[StudentFeatures] = Field(min_length=1, max_length=500)
    partial: bool = False


def get_model() -> PredictionService:
    service = get_service()
    if not service.status()["ready"]:
        raise HTTPException(status_code=503, detail={
            "code": "model_unavailable", "message": service.status()["reason"]})
    return service


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    started = time.perf_counter()
    response: Response = await call_next(request)
    duration = round(1000 * (time.perf_counter() - started), 2)
    response.headers["x-request-id"] = request_id
    LOGGER.info("request_completed", extra={"event": "request_completed", "request_id": request_id,
                                            "route": request.url.path, "status": response.status_code,
                                            "duration_ms": duration})
    return response


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "")
    LOGGER.exception("request_failed", extra={"event": "request_failed", "request_id": request_id,
                                             "route": request.url.path, "status": 500})
    return JSONResponse(status_code=500, content={
        "error": "internal_error", "request_id": request_id,
        "message": "The request could not be completed. No internal details are exposed."})


@app.exception_handler(RequestValidationError)
async def _invalid_request(request: Request, exc: RequestValidationError):
    """Stable 422 envelope; validation payloads are sanitised (non-finite inputs must not leak)."""
    details = [{"location": ".".join(str(part) for part in error.get("loc", [])),
                "message": str(error.get("msg", "invalid value")),
                "type": str(error.get("type", "value_error"))}
               for error in exc.errors()]
    return JSONResponse(status_code=422, content={
        "error": "invalid_request", "code": "validation_error",
        "request_id": getattr(request.state, "request_id", ""), "details": details})


@app.exception_handler(ServiceUnavailable)
async def _unavailable(request: Request, exc: ServiceUnavailable):
    return JSONResponse(status_code=503, content={
        "error": "model_unavailable", "message": str(exc),
        "request_id": request.headers.get("x-request-id", "")})


@app.get("/health", summary="Liveness probe")
def health() -> dict:
    service = get_service()
    return {"status": "ok", "model": "student_performance_ann", "classes": LABELS,
            "mode": service.status()["mode"], "schema_version": SCHEMA_VERSION}


@app.get("/ready", summary="Readiness probe (requires a verified model)")
def ready() -> Response:
    service = get_service()
    payload = service.status()
    status_code = 200 if payload["ready"] else 503
    return JSONResponse(status_code=status_code, content=payload)


@app.get("/version", summary="Active model version and calibration status")
def version() -> dict:
    return get_service().status()


@app.get("/schema", summary="Feature contract, domains and training ranges")
def schema() -> dict:
    service = get_service()
    contract = service.schema()
    training = {}
    if service.status()["mode"] == "bundle":
        import json

        from .bundle import active_pointer

        pointer = active_pointer(service.models_root)
        path = service.models_root / pointer["path"] / "reference_profile.json"
        if path.exists():
            reference = json.loads(path.read_text(encoding="utf-8"))
            training = {name: {"min": stats["min"], "max": stats["max"], "mean": stats["mean"],
                              "std": stats["std"]}
                        for name, stats in reference.get("features", {}).items()}
    return {
        "features": [{"name": name, **{key: value for key, value in (training.get(name) or {}).items()},
                      "domain_min": BY_NAME[name].minimum, "domain_max": BY_NAME[name].maximum,
                      "unit": BY_NAME[name].unit}
                     for name in FEATURE_NAMES],
        "classes": LABELS,
        "note": "Ranges are observed training ranges, not eligibility limits; values outside them are flagged.",
        "contract": contract,
    }


@app.post("/predict", summary="Predict one student's category")
def predict(request: StudentFeatures) -> dict:
    service = get_model()
    try:
        return service.predict(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_features", "message": str(exc)}) from exc


@app.post("/predict/batch", summary="Predict a bounded batch of rows")
def predict_batch(request: BatchRequest) -> dict:
    service = get_model()
    rows = [row.model_dump() for row in request.rows]
    predictions, errors = [], []
    for index, row in enumerate(rows):
        try:
            predictions.append(service.predict(row))
        except ValueError as exc:
            errors.append({"row": index + 1, "message": str(exc)})
            if not request.partial:
                raise HTTPException(status_code=422, detail={
                    "code": "invalid_row", "row": index + 1, "message": str(exc)}) from exc
    return {"count": len(predictions), "requested": len(rows), "status": "complete" if not errors else "partial",
            "predictions": predictions, "errors": errors, "model_version": service.status()["model_version"]}


@app.post("/predict/batch/csv", summary="Validate and score an uploaded CSV body")
async def predict_batch_csv(request: Request, partial: bool = False) -> dict:
    service = get_model()
    payload = await request.body()
    try:
        parsed = batch_module.read_batch(payload, partial=partial,
                                         max_rows=int(os.environ.get("SPA_MAX_BATCH_ROWS", 5000)))
    except batch_module.BatchError as exc:
        raise HTTPException(status_code=422, detail={
            "code": "invalid_file", "message": str(exc), "issues": exc.issues}) from exc
    predictions = service.predict_many(parsed["valid_rows"])
    report = batch_module.build_report(parsed["valid_rows"], predictions,
                                       model_version=service.status()["model_version"],
                                       schema_version=SCHEMA_VERSION, scope="uploaded_rows")
    return {"validation": {key: parsed[key] for key in
                           ("rows_received", "rows_valid", "rows_rejected", "status", "correlation_id")},
            "report": {key: value for key, value in report.items() if key != "csv"}}


@app.post("/explain", summary="Explain one prediction (may be slower than /predict)")
def explain(request: StudentFeatures, target_class: str | None = None) -> dict:
    service = get_model()
    return service.explain(request.model_dump(), target_class=target_class)


@app.get("/openapi.json", include_in_schema=False)
def openapi(request: Request):
    return app.openapi()


@app.get("/docs", include_in_schema=False)
def docs_redirect():
    return PlainTextResponse("Interactive docs: /docs (Swagger UI) is served by FastAPI.", status_code=200)


def create_app() -> FastAPI:
    return app
