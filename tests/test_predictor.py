import json
from pathlib import Path
import unittest
import pandas as pd
from fastapi.testclient import TestClient
from api import app
from inference import FEATURES, LABELS, predict_features

ROOT = Path(__file__).resolve().parents[1]

class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = pd.read_csv(ROOT / 'data' / 'student_data.csv').iloc[0]
        cls.features = {name: float(cls.row[name]) for name in FEATURES}
        cls.client = TestClient(app)

    def test_prediction_has_three_probabilities(self):
        result = predict_features(self.features)
        self.assertIn(result['predicted_category'], LABELS)
        self.assertEqual(set(result['probabilities']), set(LABELS))
        self.assertAlmostEqual(sum(result['probabilities'].values()), 1.0, places=5)
        self.assertAlmostEqual(result['confidence'], max(result['probabilities'].values()), places=6)

    def test_invalid_feature_schema_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_features({k:v for k,v in self.features.items() if k != FEATURES[0]})
        with self.assertRaises(ValueError):
            predict_features({**self.features, 'unexpected_feature': 1})

    def test_health_and_schema_endpoints(self):
        health = self.client.get('/health')
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()['status'], 'ok')
        schema = self.client.get('/schema')
        self.assertEqual(schema.status_code, 200)
        self.assertEqual([item['name'] for item in schema.json()['features']], FEATURES)

    def test_prediction_endpoint(self):
        response = self.client.post('/predict', json=self.features)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertIn(result['predicted_category'], LABELS)
        self.assertAlmostEqual(sum(result['probabilities'].values()), 1.0, places=5)

    def test_unexpected_api_fields_are_rejected(self):
        response = self.client.post('/predict', json={**self.features, 'student_id':'STU00001'})
        self.assertEqual(response.status_code, 422)

if __name__ == '__main__':
    unittest.main()
