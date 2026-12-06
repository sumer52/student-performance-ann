from student_performance import monitoring
from student_performance.schema import FEATURE_NAMES


def test_drift_states(dataset):
    from student_performance.data import reference_profile

    reference = reference_profile(dataset, FEATURE_NAMES)
    stable = monitoring.monitor(reference, dataset.head(400), min_sample=200)
    assert stable["status"] in {"normal", "warn"}
    assert set(stable["features"]) == set(FEATURE_NAMES)

    shifted = dataset.head(400).copy()
    shifted["study_hours_per_week"] = shifted["study_hours_per_week"] * 0.4
    shift_report = monitoring.monitor(reference, shifted, min_sample=200)
    assert shift_report["features"]["study_hours_per_week"]["state"] in {"warn", "alert"}
    assert shift_report["status"] in {"warn", "alert"}

    tiny = dataset.head(20)
    insufficient = monitoring.monitor(reference, tiny, min_sample=200)
    assert insufficient["status"] == "insufficient_data"
    assert insufficient["features"] == {}


def test_psi_is_zero_for_identical_distribution():
    import numpy as np

    edges = np.array([10, 15, 20, 25, 30, 40], dtype=float)
    values = np.array([11, 13, 16, 18, 19, 21, 22, 23, 26, 30, 38] * 20, dtype=float)
    counts, _ = np.histogram(values, bins=edges)
    proportions = counts / counts.sum()
    score = monitoring.psi(proportions, edges, values)
    assert score < 1e-3


def test_psi_detects_a_shift():
    import numpy as np

    edges = np.array([0, 20, 40, 60, 80, 100], dtype=float)
    values = np.array([10, 12, 15, 18] * 50, dtype=float)
    counts, _ = np.histogram(values, bins=edges)
    proportions = counts / counts.sum()
    shifted = values + 50
    assert monitoring.psi(proportions, edges, shifted) > 0.25


def test_html_report_is_written(dataset, tmp_path):
    from student_performance.data import reference_profile

    reference = reference_profile(dataset, FEATURE_NAMES)
    report = monitoring.monitor(reference, dataset.head(400), min_sample=100)
    path = monitoring.write_monitor_html(report, tmp_path / "monitor.html")
    content = path.read_text(encoding="utf-8")
    assert "PSI" in content and report["status"] in content
    assert monitoring.scenario_report(reference, dataset.head(400), min_sample=100)["insufficient_window"][
        "status"] == "insufficient_data"
