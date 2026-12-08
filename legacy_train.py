"""LEGACY pipeline (kept unchanged for provenance of the 2026-11 evidence).

This is the original 70/15/15 single-run script that produced
`reports/evidence.json` and the historical ANN artifact in `models/`.
It is preserved as `legacy-1.0.0`; the v2 system does not use it. Running it
overwrites the legacy evidence, so use a scratch directory:

    LEGACY_ROOT=/tmp/legacy python legacy_train.py
"""
from __future__ import annotations
import csv, hashlib, json, os, random, sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(os.environ.get('LEGACY_ROOT', os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parent))).resolve()
DATA = Path(os.environ.get('STUDENT_DATA_PATH', Path(__file__).resolve().parent / 'data' / 'student_data.csv')).resolve()
MODEL_DIR = ROOT / 'models'
REPORT_DIR = ROOT / 'reports'
EVIDENCE_PATH = Path(os.environ.get('ANALYSIS_EVIDENCE_PATH', REPORT_DIR / 'evidence.json')).resolve()
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
LABELS = ['Low', 'Medium', 'High']
TARGET = 'performance_category'
ID_COL = 'student_id'
FEATURES = [
    'age', 'attendance_pct', 'study_hours_per_week', 'previous_score',
    'assignment_completion_pct', 'internal_assessment_score', 'participation_score',
    'sleep_hours_per_day', 'extracurricular_hours_per_week', 'failed_subjects',
]

def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def macro_metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0,1,2], average='macro', zero_division=0)
    return {'accuracy': float(accuracy_score(y_true, y_pred)), 'macro_precision': float(p), 'macro_recall': float(r), 'macro_f1': float(f)}


def main():
    set_seeds()
    raw_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()
    df = pd.read_csv(DATA)
    if df[TARGET].isna().any():
        raise ValueError('Target labels contain missing values; resolve before training.')
    unexpected = sorted(set(df[TARGET].astype(str)) - set(LABELS))
    if unexpected:
        raise ValueError(f'Unexpected target labels: {unexpected}')
    if df[FEATURES].isna().any().any():
        raise ValueError('Input features contain missing values; resolve before training.')
    X = df[FEATURES].astype('float32')
    y = df[TARGET].map({name: i for i, name in enumerate(LABELS)}).astype('int64')

    # Stratified, student-row split: 70% train, 15% validation, 15% final holdout test.
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

    # Fit preprocessing on training rows only; the same fitted transformer is reused at inference.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype('float32')
    X_val_scaled = scaler.transform(X_val).astype('float32')
    X_test_scaled = scaler.transform(X_test).astype('float32')

    baseline = LogisticRegression(max_iter=2000, random_state=SEED, solver='lbfgs')
    baseline.fit(X_train_scaled, y_train)
    base_pred = baseline.predict(X_test_scaled)
    base_metrics = macro_metrics(y_test, base_pred)

    # A small, predeclared architecture sweep is selected on validation macro-F1 only.
    # The final holdout set is not consulted until after the configuration is fixed.
    candidates = [
        {'widths':[64,32], 'dropout':0.15},
        {'widths':[128,64], 'dropout':0.15},
        {'widths':[64,32], 'dropout':0.0},
        {'widths':[32,16], 'dropout':0.10},
    ]
    candidate_results = []
    best_key = None
    model = None
    selected = None
    history = None
    for trial, config in enumerate(candidates):
        tf.keras.backend.clear_session()
        set_seeds(SEED + trial)
        layers = [tf.keras.layers.Input(shape=(len(FEATURES),), name='student_features'),
                  tf.keras.layers.Dense(config['widths'][0], activation='relu', name='hidden_1')]
        if config['dropout'] > 0:
            layers.append(tf.keras.layers.Dropout(config['dropout'], name='dropout'))
        layers.extend([tf.keras.layers.Dense(config['widths'][1], activation='relu', name='hidden_2'),
                       tf.keras.layers.Dense(3, activation='softmax', name='class_probabilities')])
        candidate = tf.keras.Sequential(layers, name='student_performance_ann')
        candidate.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                          loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, min_delta=0.0002,
                                                     restore_best_weights=True, verbose=0)
        candidate_history = candidate.fit(X_train_scaled, y_train.to_numpy(),
                            validation_data=(X_val_scaled, y_val.to_numpy()), epochs=200, batch_size=128,
                            callbacks=[callback], verbose=0, shuffle=True)
        val_pred = candidate.predict(X_val_scaled, verbose=0).argmax(axis=1)
        val_metrics = macro_metrics(y_val, val_pred)
        result = {'trial_seed':SEED + trial, 'config':config, 'epochs_trained':len(candidate_history.history['loss']),
                  'validation_metrics':val_metrics, 'best_validation_loss':float(min(candidate_history.history['val_loss']))}
        candidate_results.append(result)
        key = (val_metrics['macro_f1'], val_metrics['accuracy'])
        if best_key is None or key > best_key:
            best_key, model, selected, history = key, candidate, config, candidate_history
    ann_proba = model.predict(X_test_scaled, verbose=0)
    ann_pred = ann_proba.argmax(axis=1)
    ann_metrics = macro_metrics(y_test, ann_pred)

    model_path = MODEL_DIR / 'student_performance.keras'
    model.save(model_path)
    joblib.dump(scaler, MODEL_DIR / 'scaler.joblib')
    bounds = {f: {'min': float(df[f].min()), 'max': float(df[f].max()), 'median': float(df[f].median()),
                  'mean': float(df[f].mean()), 'dtype': str(df[f].dtype)} for f in FEATURES}
    architecture = [f"Dense({selected['widths'][0]}, ReLU)"]
    if selected['dropout'] > 0:
        architecture.append(f"Dropout({selected['dropout']})")
    architecture.extend([f"Dense({selected['widths'][1]}, ReLU)", 'Dense(3, Softmax)'])
    metadata = {'features': FEATURES, 'labels': LABELS, 'target': TARGET, 'id_column_excluded': ID_COL,
                'seed': SEED, 'dataset_sha256': raw_hash, 'feature_bounds': bounds,
                'model_architecture': architecture, 'selected_ann_config': selected,
                'scaler': 'StandardScaler fit only on training partition'}
    (MODEL_DIR / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')

    cm_base = confusion_matrix(y_test, base_pred, labels=[0,1,2]).tolist()
    cm_ann = confusion_matrix(y_test, ann_pred, labels=[0,1,2]).tolist()
    report = classification_report(y_test, ann_pred, labels=[0,1,2], target_names=LABELS, output_dict=True, zero_division=0)
    class_report = {label: {metric: float(report[label][metric]) for metric in ['precision','recall','f1-score','support']} for label in LABELS}
    profile = {
        'rows': int(len(df)), 'columns': int(df.shape[1]), 'column_names': list(df.columns),
        'dtypes': {c: str(t) for c,t in df.dtypes.items()}, 'missing_by_column': {c:int(n) for c,n in df.isna().sum().items()},
        'duplicate_rows': int(df.duplicated().sum()), 'unique_student_ids': int(df[ID_COL].nunique()),
        'target_counts': {label: int((df[TARGET] == label).sum()) for label in LABELS},
        'target_shares_pct': {label: float(100*(df[TARGET] == label).mean()) for label in LABELS},
        'feature_summary': {f: {'min': float(df[f].min()), 'median': float(df[f].median()), 'mean': float(df[f].mean()), 'max': float(df[f].max())} for f in FEATURES},
    }
    # Independent raw-file cross-check: parse the source again with the standard CSV reader.
    independent_counts = {label: 0 for label in LABELS}
    independent_rows = 0
    with DATA.open(newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            independent_rows += 1
            independent_counts[row[TARGET]] += 1
    raw_check = {'rows': independent_rows, 'target_counts': independent_counts,
                 'matches_pandas_profile': independent_rows == len(df) and independent_counts == profile['target_counts'],
                 'sha256': raw_hash}
    if not raw_check['matches_pandas_profile']:
        raise AssertionError('Independent source check disagrees with the analysis profile.')

    evidence = {
        'project': 'AI-Based Student Performance Risk Predictor',
        'analysis_timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'source': {'file': 'data/student_data.csv', 'sha256': raw_hash, 'filters': 'none', 'grain': 'one row per student'},
        'comparison_plan': [
            {'question':'How balanced are the supplied target classes?', 'grain':'student row', 'population':'all supplied rows', 'unit':'students (and share of 15,000)', 'finding':profile['target_counts'], 'derivation':'count rows by performance_category; shares are class count / 15,000 × 100', 'form':'categorical-bars', 'reason':'three mutually exclusive target classes; display exact counts and class balance'},
            {'question':'Does the ANN improve on a simple baseline on unseen data?', 'grain':'student row', 'population':'stratified 15% holdout test set; same 2,250 rows for both models', 'unit':'percent', 'finding':{'logistic_regression':base_metrics,'ann':ann_metrics}, 'derivation':'accuracy and macro precision/recall/F1 from identical held-out predictions; percentages = metric × 100', 'form':'categorical-bars grouped', 'reason':'direct side-by-side comparison of the same four bounded metrics and same test population'}
        ],
        'dataset_profile': profile,
        'split': {'seed':SEED, 'train_rows':int(len(X_train)), 'validation_rows':int(len(X_val)), 'test_rows':int(len(X_test)), 'proportions':'70/15/15, stratified by target'},
        'target_encoding': {label:i for i,label in enumerate(LABELS)},
        'baseline': {'name':'Logistic Regression', 'metrics':base_metrics, 'confusion_matrix':cm_base},
        'ann': {'architecture':metadata['model_architecture'], 'selection_rule':'highest validation macro-F1, then validation accuracy', 'candidate_results':candidate_results, 'selected_config':selected, 'optimizer':'Adam(learning_rate=0.001)', 'loss':'sparse categorical cross-entropy', 'batch_size':128, 'max_epochs':200, 'epochs_trained':len(history.history['loss']), 'best_validation_loss':float(min(history.history['val_loss'])), 'metrics':ann_metrics, 'confusion_matrix':cm_ann, 'per_class':class_report},
        'raw_independent_check': raw_check,
        'caveats': ['The supplied labels are treated as ground truth for this assignment; no label-generation methodology or time period was provided.', 'Test metrics measure agreement with these supplied labels, not causal impact or validated real-world student outcomes.', 'Confidence is the model softmax score, not a calibrated probability of an individual student outcome.']
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    (ROOT / 'reports' / 'evidence.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'rows':len(df), 'class_counts':profile['target_counts'], 'split':evidence['split'],
                      'baseline':base_metrics, 'ann':ann_metrics, 'epochs':len(history.history['loss']),
                      'ann_confusion_matrix':cm_ann, 'independent_check':raw_check['matches_pandas_profile'],
                      'model_bytes':model_path.stat().st_size}, indent=2))

if __name__ == '__main__':
    main()
