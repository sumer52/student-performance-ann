"""Charts and Markdown reports generated from stored numeric evidence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .schema import LABELS

# Design tokens shared with DESIGN.md (light academic analytics palette).
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
SURFACE = "#FFFFFF"
ACTION = "#0F766E"
CLASS_COLORS = {"Low": "#B45309", "Medium": "#0F766E", "High": "#4338CA"}
SEQUENTIAL = ["#F0FDFA", "#99F6E4", "#2DD4BF", "#0D9488", "#0F766E", "#115E59", "#134E4A"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 12, "axes.titleweight": "600", "axes.labelsize": 10,
    "font.size": 10, "axes.grid": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})


def _save(figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


def figure_class_balance(counts: dict, path: Path, title: str = "Class balance") -> Path:
    figure, axis = plt.subplots(figsize=(6, 3.2))
    labels = list(counts)
    values = [counts[label] for label in labels]
    bars = axis.bar(labels, values, color=[CLASS_COLORS.get(label, ACTION) for label in labels], width=0.6)
    axis.set_ylabel("Students")
    axis.set_title(f"{title} (n={sum(values):,})")
    total = sum(values) or 1
    for bar, value in zip(bars, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}\n{100 * value / total:.1f}%",
                  ha="center", va="bottom", fontsize=9, color=INK)
    axis.set_ylim(0, max(values) * 1.2)
    return _save(figure, path)


def figure_correlation(matrix: dict, features: list[str], path: Path, title: str) -> Path:
    array = np.array([[matrix[a][b] if matrix[a][b] is not None else np.nan for b in features] for a in features])
    figure, axis = plt.subplots(figsize=(1 + 0.42 * len(features), 1 + 0.38 * len(features)))
    image = axis.imshow(array, cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(features)), [name.replace("_", " ") for name in features], rotation=45, ha="right", fontsize=7)
    axis.set_yticks(range(len(features)), [name.replace("_", " ") for name in features], fontsize=7)
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Correlation")
    for i in range(len(features)):
        for j in range(len(features)):
            value = array[i, j]
            if not np.isnan(value):
                axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=5,
                          color="white" if abs(value) > 0.55 else INK)
    return _save(figure, path)


def figure_confusion(payload: dict, path: Path) -> Path:
    matrix = np.array(payload["raw"], dtype=float)
    normalized = np.array(payload["row_normalized"], dtype=float)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for axis, data, title, fmt in (
            (axes[0], matrix, "Counts", "{:.0f}"),
            (axes[1], normalized, "Row-normalised (recall)", "{:.2f}")):
        image = axis.imshow(data, cmap="BuGn", vmin=0)
        axis.set_xticks(range(3), LABELS)
        axis.set_yticks(range(3), LABELS)
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(f"{payload.get('title', 'Confusion matrix')} — {title}")
        for i in range(3):
            for j in range(3):
                axis.text(j, i, fmt.format(data[i, j]), ha="center", va="center",
                          color="white" if data[i, j] > data.max() * 0.55 else INK)
        del image
    figure.text(0.5, -0.02, f"Partition: {payload.get('partition', 'n/a')} · rows: {payload.get('total')}",
                ha="center", fontsize=8, color=MUTED)
    return _save(figure, path)


def figure_learning_curves(histories: list[dict], path: Path, title: str = "ANN learning curves") -> Path:
    if not histories:
        return path
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    colors = [ACTION, "#4338CA", "#B45309", "#0E7490", "#7C3AED"]
    for index, entry in enumerate(histories):
        history = entry["history"]
        epochs = np.arange(1, len(history["loss"]) + 1)
        color = colors[index % len(colors)]
        label = f"fold {entry['fold']} (best epoch {entry.get('best_epoch')})"
        axes[0].plot(epochs, history["loss"], color=color, linewidth=1.6, label=label)
        axes[0].plot(epochs, history["val_loss"], color=color, linewidth=1.2, linestyle="--")
        if history.get("learning_rate"):
            axes[1].plot(epochs, history["learning_rate"], color=color, linewidth=1.4, label=label)
    axes[0].set_title("Loss (solid train, dashed internal validation)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[1].set_title("Learning rate")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning rate")
    axes[0].legend(fontsize=7, frameon=False)
    figure.suptitle(title, fontsize=12, color=INK)
    return _save(figure, path)


def figure_reliability(report: dict, path: Path, title: str = "Reliability") -> Path:
    figure, axis = plt.subplots(figsize=(5.2, 4))
    axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Perfect calibration")
    for key, color, label in (("before", "#B45309", "Before calibration"),
                              ("after", ACTION, "After calibration")):
        rows = [row for row in report[key]["reliability"]["rows"] if row["count"] > 0]
        axis.plot([row["mean_confidence"] for row in rows], [row["accuracy"] for row in rows],
                  marker="o", color=color, linewidth=1.6, label=label)
    axis.set_xlabel("Mean predicted confidence")
    axis.set_ylabel("Observed accuracy")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(f"{title} (ECE before {report['before']['ece']:.3f}, after {report['after']['ece']:.3f})")
    axis.legend(fontsize=8, frameon=False)
    return _save(figure, path)


def figure_importance(table: list[dict], path: Path, title: str = "Permutation importance (macro F1)") -> Path:
    rows = sorted(table, key=lambda row: row["mean_importance"])[-12:]
    figure, axis = plt.subplots(figsize=(6.4, 0.34 * len(rows) + 1.4))
    axis.barh([row["feature"].replace("_", " ") for row in rows],
              [row["mean_importance"] for row in rows],
              xerr=[row["std"] for row in rows], color=ACTION, height=0.6,
              error_kw={"ecolor": MUTED, "elinewidth": 0.8})
    axis.axvline(0, color=MUTED, linewidth=0.8)
    axis.set_xlabel("Drop in macro F1 when permuted")
    axis.set_title(title)
    return _save(figure, path)


def figure_shap_global(mean_abs: dict, path: Path, title: str = "Mean |SHAP| by class") -> Path:
    features = list(next(iter(mean_abs.values())).keys())
    order = sorted(features, key=lambda name: -sum(mean_abs[label][name] for label in LABELS))[:10]
    figure, axis = plt.subplots(figsize=(7, 0.4 * len(order) + 1.6))
    positions = np.arange(len(order))
    width = 0.26
    for index, label in enumerate(LABELS):
        axis.barh(positions + (index - 1) * width, [mean_abs[label][name] for name in order],
                  height=width, color=CLASS_COLORS[label], label=label)
    axis.set_yticks(positions, [name.replace("_", " ") for name in order])
    axis.invert_yaxis()
    axis.set_xlabel("Mean |contribution| to predicted probability")
    axis.set_title(title)
    axis.legend(fontsize=8, frameon=False)
    return _save(figure, path)


def figure_comparison(table: list[dict], path: Path, title: str = "Development CV macro F1") -> Path:
    rows = sorted([row for row in table if row.get("cv_macro_f1_mean") is not None],
                  key=lambda row: row["cv_macro_f1_mean"])
    figure, axis = plt.subplots(figsize=(7, 0.42 * len(rows) + 1.4))
    axis.barh([row["label"] for row in rows], [row["cv_macro_f1_mean"] for row in rows],
              xerr=[row.get("cv_macro_f1_std") or 0 for row in rows], color=ACTION, height=0.6,
              error_kw={"ecolor": MUTED, "elinewidth": 0.8})
    axis.set_xlim(0, 1)
    axis.set_xlabel("Macro F1 (development cross-validation, mean ± SD across folds)")
    axis.set_title(title)
    for index, row in enumerate(rows):
        axis.text(row["cv_macro_f1_mean"] + 0.01, index, f"{row['cv_macro_f1_mean']:.3f}",
                  va="center", fontsize=8, color=INK)
    return _save(figure, path)


def md_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    headers = list(headers)
    body = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        body.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(body) + "\n"


def pct(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{100 * float(value):.{digits}f}%"


def num(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def write_text(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=float) + "\n", encoding="utf-8")
    return path
