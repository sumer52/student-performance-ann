"""FastAPI serving layer for the saved student-performance ANN."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from inference import FEATURES, METADATA, predict_features

app = FastAPI(
    title='Student Performance Risk Predictor API',
    description='Educational demo API for the saved three-class ANN. Predictions are not decisions about students.',
    version='1.0.0',
)

class StudentFeatures(BaseModel):
    model_config = ConfigDict(extra='forbid')
    age: float = Field(description='Student age in years')
    attendance_pct: float = Field(description='Attendance, percent 0–100')
    study_hours_per_week: float = Field(description='Study time per week, hours')
    previous_score: float = Field(description='Previous score, dataset score units')
    assignment_completion_pct: float = Field(description='Assignment completion, percent 0–100')
    internal_assessment_score: float = Field(description='Internal assessment, dataset score units')
    participation_score: float = Field(description='Participation score, dataset scale')
    sleep_hours_per_day: float = Field(description='Sleep time per day, hours')
    extracurricular_hours_per_week: float = Field(description='Extracurricular time per week, hours')
    failed_subjects: float = Field(description='Number of failed subjects')

@app.get('/health')
def health():
    return {'status': 'ok', 'model': 'student_performance_ann', 'classes': METADATA['labels']}

@app.get('/schema')
def schema():
    return {
        'features': [{'name': name, **METADATA['feature_bounds'][name]} for name in FEATURES],
        'classes': METADATA['labels'],
        'note': 'Ranges shown are observed in the supplied training dataset, not universal eligibility limits.'
    }

@app.post('/predict')
def predict(request: StudentFeatures):
    try:
        return predict_features(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
