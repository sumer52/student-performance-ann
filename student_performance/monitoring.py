"""Data and prediction drift monitoring against a versioned training reference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .schema import FEATURE_NAMES, LABELS

SMOOTHING = 1e-6


def psi(reference_proportions: Iterable[float], expected_edges: Iterable[float],
        values: Iterable[float], bins: int = 10) -> float:
    """Population Stability Index with fixed reference edges and additive smoothing."""
    expected = np.asarray(list(reference_proportions), dtype=float)
    edges = np.asarray(list(expected_edges), dtype=float)
    sample = np.asarray(list(values), dtype=float)
    sample = sample[np.isfinite(sample)]
    if len(edges) < 2:
        return 0.0
    counts, _ = np.histogram(sample, bins=edges)
    if counts.sum() == 0:
        return 0.0
    actual = counts / counts.sum()
    length = min(len(expected), len(actual))
    expected = np.clip(expected[:length], SMOOTHING, None)
    actual = np.clip(actual[:length], SMOOTHING, None)
    expected = expected / expected.sum()
    actual = actual / actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def monitor(reference: dict, current: pd.DataFrame, *, warnings_threshold: float = 0.10,
            alert_threshold: float = 0.25, min_sample: int = 200,
            predictions: np.ndarray | None = None, bins: int = 10) -> dict:
    """Return per-feature drift with an explicit insufficient_data state."""
    rows = int(len(current))
    if rows < min_sample:
        return {
            "status": "insufficient_data",
            "rows": rows,
            "min_sample": min_sample,
            "reason": f"{rows} rows is below the {min_sample}-row minimum window",
            "features": {},
            "thresholds": {"warn": warnings_threshold, "alert": alert_threshold},
        }
    features = {}
    alerts = []
    for name in FEATURE_NAMES:
        stats = reference.get("features", {}).get(name)
        if not stats or name not in current.columns:
            continue
        values = current[name].astype(float)
        psi_value = psi(stats["expected_proportions"], stats["edges"], values.to_numpy(), bins)
        reference_sample = _reference_sample(stats, name)
        ks = ks_2samp(reference_sample, values.dropna().to_numpy()) if len(reference_sample) else None
        if psi_value >= alert_threshold:
            state = "alert"
        elif psi_value >= warnings_threshold:
            state = "warn"
        else:
            state = "normal"
        if state == "alert":
            alerts.append(name)
        features[name] = {
            "psi": round(psi_value, 5),
            "state": state,
            "missing_rate_current": round(float(values.isna().mean()), 6),
            "missing_rate_reference": stats.get("missing_rate", 0.0),
            "ks_statistic": round(float(ks.statistic), 5) if ks is not None else None,
            "ks_p_value": round(float(ks.pvalue), 6) if ks is not None else None,
            "current_mean": _num(values.mean()),
            "reference_mean": stats.get("mean"),
            "ks_note": "p-values assume independent rows and ignore multiple testing; treat as advisory",
        }
    payload = {
        "status": "alert" if alerts else ("warn" if any(f["state"] == "warn" for f in features.values()) else "normal"),
        "rows": rows,
        "min_sample": min_sample,
        "thresholds": {"warn": warnings_threshold, "alert": alert_threshold, "bins": bins,
                       "rationale": "PSI <0.10 stable, 0.10-0.25 monitor, >0.25 material shift (industry rule of thumb)"},
        "features": features,
        "alert_features": alerts,
        "prediction_note": "A drift signal is not proof of lost accuracy; outcomes are needed for that.",
    }
    if predictions is not None and len(predictions) == rows:
        counts = {label: int((predictions == index).sum()) for index, label in enumerate(LABELS)}
        payload["prediction_distribution"] = {
            label: {"count": counts[label], "share": round(counts[label] / rows, 5)} for label in LABELS}
        payload["prediction_note"] = ("Prediction distribution shift can precede label drift; "
                                      "compare with the reference mix before acting.")
    return payload


def _reference_sample(stats: dict, name: str, n: int = 2000) -> np.ndarray:
    mean, std = stats.get("mean"), stats.get("std")
    if mean is None or std is None:
        return np.array([])
    rng = np.random.default_rng(0)
    low, high = stats.get("min", mean - 3 * std), stats.get("max", mean + 3 * std)
    sample = rng.normal(mean, max(std, 1e-9), n)
    return np.clip(sample, low, high)


def scenario_report(reference: dict, current: pd.DataFrame, *, min_sample: int = 200,
                    seed: int = 42) -> dict:
    """Exercise normal, shifted and too-small windows and save the machine-readable outcome."""
    rng = np.random.default_rng(seed)
    stable = current.sample(n=min(len(current), 500), random_state=seed).copy()
    shifted = stable.copy()
    for name in ("study_hours_per_week", "attendance_pct"):
        if name in shifted:
            shifted[name] = shifted[name] * 0.6
    small = current.head(max(10, min_sample // 4)).copy()
    output = {
        "reference_rows": reference.get("rows"),
        "stable_window": monitor(reference, stable, min_sample=min(min_sample, len(stable))),
        "shifted_window": monitor(reference, shifted, min_sample=min(min_sample, len(shifted))),
        "insufficient_window": monitor(reference, small, min_sample=min_sample + 1),
        "note": "Synthetic windows built from the frozen dataset; no personal data leaves the repository.",
    }
    del rng
    return output


def write_monitor_html(report: dict, path: Path, title: str = "Drift monitoring") -> Path:
    rows = []
    for name, stats in report.get("features", {}).items():
        rows.append(
            f"<tr><td>{name}</td><td>{stats['psi']}</td><td>{stats['state']}</td>"
            f"<td>{stats.get('current_mean')}</td><td>{stats.get('reference_mean')}</td>"
            f"<td>{stats.get('ks_statistic')}</td></tr>")
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;color:#0f172a}}
table{{border-collapse:collapse;width:100%;max-width:900px}}
th,td{{border:1px solid #cbd5e1;padding:.4rem .6rem;text-align:left;font-size:.9rem}}
th{{background:#f1f5f9}}.alert{{color:#b91c1c;font-weight:600}}</style></head><body>
<h1>{title}</h1>
<p>Status: <strong class="{report.get('status')}">{report.get('status')}</strong> ·
rows: {report.get('rows')} · minimum window: {report.get('min_sample')}</p>
<table><thead><tr><th>Feature</th><th>PSI</th><th>State</th><th>Current mean</th>
<th>Reference mean</th><th>KS statistic</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>{report.get('prediction_note', '')}</p></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def load_reference(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(number) else round(number, 6)
