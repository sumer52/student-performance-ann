"""Hosted entrypoint for Streamlit Community Cloud.

Community Cloud installs the `requirements.txt` it finds beside the main file, so
pointing the app at this file keeps the deployment on the runtime-only dependency
set in `deploy/requirements.txt` instead of the training environment (TensorFlow,
MLflow, DVC, Jupyter, Optuna). The real interface is still `app.py`: this file only
puts the repository root on the path and runs it.

Main file path to enter when deploying: `deploy/cloud_app.py`
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

runpy.run_path(str(REPO_ROOT / "app.py"), run_name="__main__")
