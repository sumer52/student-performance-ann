"""Command contract: validate · train · benchmark · evaluate · report · monitor · verify."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, evaluation, features, reporting, splits
from .bundle import (BundleError, active_pointer, list_bundles, load_bundle, rollback, verify_bundle)
from .config import ConfigError, load_config, project_root
from .models import encode_labels
from .monitoring import monitor, write_monitor_html
from .pipeline import run_benchmark, run_validation
from .schema import LABELS, TARGET

def _upgrade_ledger() -> Path:
    """Ledger of the project the CLI runs in, never a path inside the installed package."""
    return project_root() / "docs" / "upgrade_status.csv"
VALID_STATUSES = {"not_started", "in_progress", "passed", "blocked"}


def _config(path: str | None):
    return load_config(path)


def cmd_validate(args: argparse.Namespace) -> int:
    report = run_validation(_config(args.config))
    print(json.dumps({key: value for key, value in report.items() if key != "audit"}, indent=2, default=str))
    return 0 if report["ok"] else 1


def cmd_benchmark(args: argparse.Namespace) -> int:
    summary = run_benchmark(_config(args.config), run_id=args.run_id,
                            evaluate_now=not args.skip_evaluation)
    print(json.dumps({"run_id": summary["run_id"], "model_version": summary["model_version"],
                      "champion": summary["champion"]["family"],
                      "cv_macro_f1": summary["champion"]["cv_macro_f1_mean"],
                      "evaluation_macro_f1": summary["evaluation"].get("macro_f1"),
                      "run_dir": summary["run_dir"]}, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    config = _config(args.config)
    run_dir = config.path("reports") / "runs" / args.run_id
    release = json.loads((run_dir / "release.json").read_text(encoding="utf-8"))
    version_dir = config.path("artifacts") / release["pointer"]["path"]
    model, manifest = load_bundle(version_dir)
    manifest_frame, meta = splits.load_manifest(config.path("reports") / "splits")
    frame, _ = data.load_dataset(config.path("data"))
    engineered = features.engineer_frame(frame)
    partitions = splits.subsets(engineered, manifest_frame)
    evaluation_frame = partitions["evaluation"]
    labels = encode_labels(evaluation_frame[TARGET])
    proba = model.predict_proba(evaluation_frame)
    metrics = evaluation.classification_metrics(labels, proba.argmax(axis=1), proba)
    uses_path = run_dir / "evaluation_uses.json"
    uses = json.loads(uses_path.read_text(encoding="utf-8")) if uses_path.exists() else {"uses": []}
    uses["uses"].append({"run_id": args.run_id, "rows": int(len(evaluation_frame)),
                         "macro_f1": metrics["macro_f1"],
                         "note": "explicit re-evaluation of a frozen run; recorded so repeated looks are visible"})
    reporting.write_json(uses_path, uses)
    reporting.write_json(run_dir / "evaluation_recheck.json", {
        "run_id": args.run_id, "model_version": manifest["model_version"], "rows": int(len(evaluation_frame)),
        "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"], "log_loss": metrics["log_loss"],
        "uses_so_far": len(uses["uses"]),
        "warning": ("More than one evaluation look weakens the 'untouched' claim; treat later reports as "
                    "descriptive." if len(uses["uses"]) > 1 else "first recorded evaluation of this frozen run"),
    })
    print(json.dumps({"run_id": args.run_id, "macro_f1": metrics["macro_f1"],
                      "accuracy": metrics["accuracy"], "uses": len(uses["uses"])}, indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    config = _config(args.config)
    run_dir = config.path("reports") / "runs" / args.run_id
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    comparison = json.loads((run_dir / "model_comparison.json").read_text(encoding="utf-8"))
    evaluation_result = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8")) \
        if (run_dir / "evaluation.json").exists() else {}
    body = f"""# Run report — {summary['run_id']}

* Champion: `{summary['champion']}` · model version `{summary['model_version']}`
* Development CV macro F1: {reporting.num(summary.get('cv_macro_f1'))}
* Frozen evaluation macro F1: {reporting.num(summary.get('evaluation_macro_f1'))}
* Duration: {summary['duration_seconds']}s · profile `{summary['profile']}`

## Ranking

{reporting.md_table(["Rank", "Family", "CV macro F1"],
   [[row['rank'], row['family'], reporting.num(row['cv_macro_f1_mean'])] for row in comparison['rows']])}

## Evaluation

{reporting.md_table(["Metric", "Value"], [
    ["Macro F1", reporting.num(evaluation_result.get('macro_f1'))],
    ["Accuracy", reporting.num(evaluation_result.get('accuracy'))],
    ["Rows", evaluation_result.get('rows')],
])}

Evidence directory: `reports/runs/{summary['run_id']}`.
"""
    path = reporting.write_text(run_dir / "report.md", body)
    print(path)
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    config = _config(args.config)
    pointer = active_pointer(config.path("artifacts"))
    if not pointer:
        raise SystemExit("no active model bundle; run the benchmark first")
    version_dir = config.path("artifacts") / pointer["path"]
    manifest = verify_bundle(version_dir)
    reference = json.loads((version_dir / "reference_profile.json").read_text(encoding="utf-8"))
    window_path = Path(args.window) if args.window else config.path("data")
    frame = pd.read_csv(window_path)
    from .service import PredictionService

    service = PredictionService()
    sample = frame.head(int(args.rows))
    predictions = None
    try:
        predictions = np.array([LABELS.index(service.predict(row)[0] if isinstance(service.predict(row), tuple)
                                             else service.predict(row)["predicted_category"])
                                for _, row in sample.iterrows()])
    except Exception:
        predictions = None
    report = monitor(reference, sample, warnings_threshold=float(config.get("monitoring.psi_warn", 0.10)),
                     alert_threshold=float(config.get("monitoring.psi_alert", 0.25)),
                     min_sample=int(config.get("monitoring.min_sample", 200)),
                     predictions=predictions, bins=int(config.get("monitoring.psi_bins", 10)))
    out_dir = config.path("reports") / "monitoring"
    reporting.write_json(out_dir / "monitor.json", report)
    write_monitor_html(report, out_dir / "monitor.html", f"Drift — {manifest['model_version']}")
    print(json.dumps({"status": report["status"], "rows": report["rows"],
                      "alerts": report.get("alert_features"),
                      "html": str(out_dir / "monitor.html")}, indent=2))
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    config = _config(args.config)
    problems = []
    pointer = active_pointer(config.path("artifacts"))
    bundle_status = {"status": "missing"}
    if pointer:
        try:
            manifest = verify_bundle(config.path("artifacts") / pointer["path"])
            bundle_status = {"status": "verified", "model_version": manifest["model_version"],
                             "family": manifest["family"]}
        except BundleError as exc:
            problems.append(f"bundle: {exc}")
            bundle_status = {"status": "failed", "reason": str(exc)}
    else:
        problems.append("no active model bundle")
    ledger = _verify_ledger()
    problems.extend(ledger["problems"])
    payload = {"bundle": bundle_status, "ledger": ledger, "bundles_available": list_bundles(config.path("artifacts")),
               "problems": problems, "ok": not problems}
    print(json.dumps(payload, indent=2))
    return 0 if not problems else 1


def _verify_ledger() -> dict:
    ledger_path = _upgrade_ledger()
    if not ledger_path.exists():
        return {"problems": [f"ledger not found: {ledger_path}"], "rows": 0}
    frame = pd.read_csv(ledger_path, keep_default_na=False, dtype={"id": str})
    problems = []
    expected_ids = [f"{index:02d}" for index in range(1, 66)]
    if list(frame.get("id", [])) != expected_ids:
        problems.append("ledger must contain ids 01..65 in order")
    for _, row in frame.iterrows():
        if row.get("status") not in VALID_STATUSES:
            problems.append(f"upgrade {row.get('id')}: invalid status {row.get('status')!r}")
        evidence = str(row.get("evidence_path", "")).split(";")
        for item in [path.strip() for path in evidence if path.strip()]:
            candidate = project_root() / item
            if not candidate.exists():
                problems.append(f"upgrade {row.get('id')}: evidence path missing ({item})")
        if row.get("status") == "passed" and not str(row.get("validation_command", "")).strip():
            problems.append(f"upgrade {row.get('id')}: passed without a validation command")
    counts = frame["status"].value_counts().to_dict()
    return {"rows": int(len(frame)), "counts": counts, "problems": problems}


def cmd_rollback(args: argparse.Namespace) -> int:
    config = _config(args.config)
    print(json.dumps(rollback(config.path("artifacts"), args.version), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m student_performance.cli",
                                     description="Explainable student-performance prediction system")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="path to a YAML profile (default: configs/<profile>.yaml, "
                                               "then the copy shipped in the package)")
    parser.add_argument("--config", dest="config_global", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", parents=[common],
                              help="validate the dataset, build the split manifest and audit leakage")
    validate.set_defaults(func=cmd_validate)

    train = sub.add_parser("train", parents=[common],
                           help="alias for benchmark: tune, cross-validate, calibrate and release")
    train.add_argument("--run-id")
    train.add_argument("--skip-evaluation", action="store_true")
    train.set_defaults(func=cmd_benchmark)

    benchmark = sub.add_parser("benchmark", parents=[common],
                               help="full experiment: tuning, CV, calibration, evaluation, release")
    benchmark.add_argument("--run-id")
    benchmark.add_argument("--skip-evaluation", action="store_true")
    benchmark.set_defaults(func=cmd_benchmark)

    evaluate = sub.add_parser("evaluate", parents=[common],
                              help="re-score a frozen run on the evaluation partition (recorded)")
    evaluate.add_argument("--run-id", required=True)
    evaluate.set_defaults(func=cmd_evaluate)

    report = sub.add_parser("report", parents=[common], help="write a Markdown report for a stored run")
    report.add_argument("--run-id", required=True)
    report.set_defaults(func=cmd_report)

    monitor_cmd = sub.add_parser("monitor", parents=[common], help="drift report for a CSV window")
    monitor_cmd.add_argument("--window")
    monitor_cmd.add_argument("--rows", default=1000, type=int)
    monitor_cmd.set_defaults(func=cmd_monitor)

    verify = sub.add_parser("verify", parents=[common],
                            help="verify the active bundle and the 65-row upgrade ledger")
    verify.set_defaults(func=cmd_verify)

    rollback_cmd = sub.add_parser("rollback", parents=[common], help="activate an earlier verified bundle")
    rollback_cmd.add_argument("--version", required=True)
    rollback_cmd.set_defaults(func=cmd_rollback)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "config", None) is None:
        args.config = getattr(args, "config_global", None)
    try:
        return int(args.func(args))
    except (ConfigError, FileNotFoundError, ValueError, BundleError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
