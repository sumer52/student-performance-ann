import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from student_performance.schema import FEATURE_NAMES  # noqa: E402


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "data" / "student_data.csv")
    frame["student_id"] = frame["student_id"].astype(str)
    return frame


@pytest.fixture(scope="session")
def small_frame(dataset) -> pd.DataFrame:
    return dataset.sample(n=360, random_state=7).reset_index(drop=True)


@pytest.fixture()
def feature_row(dataset) -> dict:
    row = dataset.iloc[3]
    return {name: float(row[name]) for name in FEATURE_NAMES}


@pytest.fixture()
def valid_probabilities() -> np.ndarray:
    return np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7], [0.2, 0.6, 0.2]])


@pytest.fixture()
def synthetic_training() -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    rows = 90
    data = {name: rng.normal(50, 10, rows) for name in FEATURE_NAMES}
    data["failed_subjects"] = rng.integers(0, 4, rows).astype(float)
    frame = pd.DataFrame(data)
    labels = np.array([0, 1, 2] * (rows // 3))
    return frame, labels
