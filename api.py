"""FastAPI entry point (kept at the repository root for existing commands).

Run with: uvicorn api:app --host 127.0.0.1 --port 8000
"""
from student_performance.api import app, create_app  # noqa: F401

__all__ = ["app", "create_app"]
