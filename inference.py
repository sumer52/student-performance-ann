"""Load the saved ANN + preprocessing artifacts and predict one student's category."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'models'
with (MODEL_DIR / 'metadata.json').open(encoding='utf-8') as f:
    METADATA = json.load(f)
FEATURES = METADATA['features']
LABELS = METADATA['labels']
SCALER = joblib.load(MODEL_DIR / 'scaler.joblib')
MODEL = tf.keras.models.load_model(MODEL_DIR / 'student_performance.keras', compile=False)


def predict_features(features: dict) -> dict:
    """Return the predicted class and softmax scores for one feature mapping.

    Values outside the supplied dataset's observed range are accepted, but flagged;
    such extrapolation may be less reliable. The score is an uncalibrated model
    confidence, not a guaranteed real-world probability.
    """
    if not isinstance(features, dict):
        raise ValueError('features must be a JSON object keyed by the feature names.')
    missing = [name for name in FEATURES if name not in features]
    extra = [name for name in features if name not in FEATURES]
    if missing or extra:
        parts = []
        if missing: parts.append('missing: ' + ', '.join(missing))
        if extra: parts.append('unexpected: ' + ', '.join(extra))
        raise ValueError('Feature keys do not match the model schema (' + '; '.join(parts) + ').')
    values = []
    out_of_dataset_range = []
    for name in FEATURES:
        value = features[name]
        if isinstance(value, bool):
            raise ValueError(f'{name} must be numeric, not boolean.')
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f'{name} must be numeric.') from None
        if not np.isfinite(number):
            raise ValueError(f'{name} must be finite.')
        values.append(number)
        limits = METADATA['feature_bounds'][name]
        if number < limits['min'] or number > limits['max']:
            out_of_dataset_range.append(name)
    ordered = pd.DataFrame([values], columns=FEATURES, dtype=np.float32)
    scaled = SCALER.transform(ordered).astype('float32')
    probabilities = MODEL.predict(scaled, verbose=0)[0].astype(float)
    index = int(np.argmax(probabilities))
    return {
        'predicted_category': LABELS[index],
        'confidence': float(probabilities[index]),
        'probabilities': {label: float(probabilities[i]) for i, label in enumerate(LABELS)},
        'out_of_dataset_range_features': out_of_dataset_range,
        'confidence_note': 'Softmax confidence is not calibrated and is not a guaranteed probability of an individual outcome.'
    }
