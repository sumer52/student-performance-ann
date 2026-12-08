"""End-to-end experiment pipeline: audit -> splits -> tuning -> CV -> calibration ->
frozen evaluation -> explanations -> release bundle -> monitoring -> reports."""
from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import data, evaluation, features, reporting, splits
from .bundle import (activate, create_bundle, environment_summary, load_bundle, verify_bundle)
from .calibration import CalibratedModel, build_calibrator, calibration_report, choose_calibration_method
from .config import Config, configure_logging, load_config, timestamp, write_json
from .cv import fit_full_development, out_of_fold_evidence
from .explain import background_sample, local_explanation, permutation_table, shap_explanations, shuffle_shap
from .features import ENGINEERED_SPECS
from .models import (FAMILY_LABELS, FAMILIES, N_CLASSES, build_model, encode_labels, estimator_params,
                     save_model)
from .monitoring import scenario_report, write_monitor_html
from .schema import BY_NAME, FEATURE_NAMES, LABELS, SCHEMA_VERSION, TARGET, schema_payload
from .tuning import tune_family

LOGGER = configure_logging()

SIMPLICITY = {"dummy": 0, "logistic_regression": 1, "svm": 2, "random_forest": 3,
              "gradient_boosting": 4, "lightgbm": 5, "xgboost": 6, "ann": 7}
TIE_TOLERANCE = 0.005
FROZEN_KEYS = ("champion", "calibrator", "split_manifest_sha256", "dataset_sha256")


# --------------------------------------------------------------------- helpers
def _log(event: str, **fields: Any) -> None:
    LOGGER.info(event, extra={"event": event, **fields})


def _smoke_subset(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame.reset_index(drop=True)
    sampled, _ = __import__("sklearn.model_selection", fromlist=["train_test_split"]).train_test_split(
        frame, train_size=n, random_state=seed, stratify=frame[TARGET])
    return sampled.reset_index(drop=True)


def _engineered(frame: pd.DataFrame) -> pd.DataFrame:
    return features.engineer_frame(frame)


def _class_counts(frame: pd.DataFrame) -> dict:
    return {label: int((frame[TARGET] == label).sum()) for label in LABELS}


def _persist_predictions(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _fmt(mean: float | None, std: float | None) -> str:
    if mean is None:
        return "n/a"
    return f"{mean:.3f} ± {std:.3f}" if std is not None else f"{mean:.3f}"


# ------------------------------------------------------------------ validation
def run_validation(config: Config) -> dict:
    """Gate A: dataset contract, audits, frozen splits and leakage review."""
    output_dir = config.path("reports") / "validation"
    frame, dataset_sha = data.load_dataset(config.path("data"))
    validation = data.validate_dataset(frame)
    profile = data.dataset_profile(frame)
    duplicates = data.duplicate_audit(frame)
    missing = data.missing_report(frame)
    balance = data.class_balance(frame)
    outliers = data.outlier_audit(frame, frame, seed=config.seed)
    engineered = _engineered(frame)
    correlations = data.correlation_matrices(engineered, features.feature_list(True))
    manifest, meta = splits.build_split_manifest(
        engineered, features.feature_list(True), config.seed,
        float(config.get("split.calibration", 0.15)), float(config.get("split.evaluation", 0.15)),
        int(config.get("cv.folds", 5)), str(config.get("split.strategy", "stratified")), dataset_sha)
    splits.save_manifest(manifest, meta, config.path("reports") / "splits")
    leakage = data.leakage_audit(engineered, features.feature_list(True), meta)
    write_json(output_dir / "data_quality.json",
               {"validation": validation, "profile": profile, "duplicates": duplicates,
                "missing": missing, "class_balance": balance, "outliers": outliers,
                "dataset_sha256": dataset_sha})
    write_json(output_dir / "correlations.json", correlations)
    write_json(output_dir / "leakage.json", leakage)
    write_json(output_dir / "split_manifest.json", meta)
    reporting.figure_class_balance(profile["target_counts"], output_dir / "figures/class_balance.png")
    reporting.figure_correlation(correlations["pearson"], correlations["features"],
                                 output_dir / "figures/correlation_pearson.png", "Pearson correlation")
    docs = Path(__file__).resolve().parents[1] / "docs"
    reporting.write_text(docs / "data_card.md", _data_card(profile, meta, leakage, dataset_sha))
    return {"ok": validation["ok"], "dataset_sha256": dataset_sha, "rows": profile["rows"],
            "class_counts": profile["target_counts"], "errors": validation["errors"],
            "warnings": validation["warnings"], "split": meta, "leakage_critical": leakage["critical"],
            "duplicates": duplicates, "output_dir": str(output_dir)}


def _data_card(profile: dict, meta: dict, leakage: dict, dataset_sha: str) -> str:
    return f"""# Data card

**Dataset.** `data/student_data.csv`, sha256 `{dataset_sha}` · {profile['rows']:,} rows ·
{profile['columns']} columns. Tracked with DVC; the raw file is never rewritten.

**Grain.** One row per student record; no time column is present.
**Target.** `{TARGET}`, fixed class order `{', '.join(LABELS)}`. Label provenance is **unknown** — the
supplied material does not document how labels were generated.
**Prediction time.** End of the reporting period; `internal_assessment_score` is same-period, so this
is retrospective classification, not early warning.

## Class balance

{reporting.md_table(['Class', 'Rows', 'Share'], [[label, f"{profile['target_counts'][label]:,}",
   f"{100 * profile['target_counts'][label] / profile['rows']:.2f}%"] for label in LABELS])}

## Duplicates and missingness

* Exact duplicate rows: {profile['duplicate_rows']}
* Missing values per column: {sum(profile['missing_by_column'].values())} total
* Constant features: {profile['constant_features'] or 'none'}

## Split

* {meta['policy_used']}, seed {meta['seed']}, folds {meta['folds']}
* Counts: {meta['partition_counts']}
* Duplicate groups crossing partitions: {meta['group_overlap']['groups_crossing_partitions']}
* Manifest sha256: `{meta['manifest_sha256']}`

## Leakage review

* Critical findings: {len(leakage['critical'])}
* Suspicious single-feature signal: {[item['feature'] for item in leakage['single_feature_signal'][:3]]}
* Duplicate overlap: {leakage['duplicate_group_overlap']}

## Limitations

* Labels may be synthetic or rule-generated; unverified.
* Classes are treated as nominal even though their names look ordered.
* No outcome or time data exists, so performance drift cannot be measured without new labels.
"""


# ------------------------------------------------------------------- pipeline
def run_benchmark(config: Config, *, run_id: str | None = None, evaluate_now: bool = True) -> dict:
    started_at = time.time()
    run_id = run_id or f"{config.profile}-{timestamp()}"
    run_dir = config.path("reports") / "runs" / run_id
    figures = run_dir / "figures"
    for path in (run_dir, figures, run_dir / "predictions", run_dir / "metrics", run_dir / "tuning"):
        path.mkdir(parents=True, exist_ok=True)
    _log("run_started", run_id=run_id, profile=config.profile)

    # Preserve the historical evidence under a clearly identified legacy folder.
    legacy_dir = config.path("reports") / "legacy"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    source_evidence = config.path("reports") / "evidence.json"
    if source_evidence.exists() and not (legacy_dir / "evidence.json").exists():
        shutil.copy2(source_evidence, legacy_dir / "evidence.json")

    # ---------------------------------------------------------------- stage 1
    frame, dataset_sha = data.load_dataset(config.path("data"))
    if config.profile == "smoke":
        frame = _smoke_subset(frame, int(config.get("data.smoke_rows", 900)), config.seed)
    validation = data.validate_dataset(frame)
    write_json(run_dir / "data_quality.json", validation)
    if not validation["ok"]:
        _log("validation_failed", run_id=run_id)
        raise SystemExit(f"dataset validation failed: {validation['errors']}")
    profile = data.dataset_profile(frame)
    duplicates = data.duplicate_audit(frame)
    missing = data.missing_report(frame)
    balance = data.class_balance(frame, "all")
    outliers = data.outlier_audit(frame, frame, contamination=0.02, seed=config.seed)
    audit = {"validation": validation, "profile": profile, "duplicates": duplicates,
             "missing": missing, "class_balance": balance, "outliers": outliers}
    write_json(run_dir / "data_audit.json", audit)
    reporting.figure_class_balance(profile["target_counts"], figures / "class_balance.png")

    engineered = _engineered(frame)
    correlations = data.correlation_matrices(engineered, features.feature_list(True))
    write_json(run_dir / "correlations.json", correlations)
    reporting.figure_correlation(correlations["pearson"], correlations["features"],
                                 figures / "correlation_pearson.png", "Pearson correlation (all supplied rows)")
    reporting.figure_correlation(correlations["spearman"], correlations["features"],
                                 figures / "correlation_spearman.png", "Spearman correlation (all supplied rows)")

    # ---------------------------------------------------------------- stage 2
    manifest, manifest_meta = splits.build_split_manifest(
        engineered, features.feature_list(True), config.seed,
        float(config.get("split.calibration", 0.15)), float(config.get("split.evaluation", 0.15)),
        int(config.get("cv.folds", 5)), str(config.get("split.strategy", "stratified")), dataset_sha)
    splits.save_manifest(manifest, manifest_meta, config.path("reports") / "splits")
    write_json(run_dir / "split_manifest.json", manifest_meta)
    partitions = splits.subsets(engineered, manifest)
    dev, calibration_frame, evaluation_frame = (partitions["dev"], partitions["calibration"],
                                                partitions["evaluation"])
    folds = splits.fold_indices(manifest)
    leakage = data.leakage_audit(engineered, features.feature_list(True), manifest_meta)
    write_json(run_dir / "leakage.json", leakage)

    reference = data.reference_profile(dev, features.feature_list(True), int(config.get("monitoring.psi_bins", 10)))
    write_json(run_dir / "reference_profile.json", reference)
    imputer = data.fit_imputer(dev, FEATURE_NAMES, bool(config.get("data.missing_indicators", False)))
    training_bounds = {name: {"min": float(dev[name].min()), "max": float(dev[name].max()),
                              "mean": float(dev[name].mean()), "std": float(dev[name].std())}
                       for name in FEATURE_NAMES}
    feature_availability = {
        "prediction_time": "end of the current reporting period (retrospective classification)",
        "features": {name: {"group": BY_NAME[name].group, "unit": BY_NAME[name].unit,
                            "available_at_prediction_time": True,
                            "same_period": name in {"internal_assessment_score", "assignment_completion_pct",
                                                    "participation_score", "failed_subjects"}}
                     for name in FEATURE_NAMES},
        "engineered": ENGINEERED_SPECS,
        "note": ("internal_assessment_score is a same-period assessment measure, so this is retrospective "
                 "label classification, not early warning before the period ends."),
    }
    write_json(run_dir / "feature_contract.json", feature_availability)

    # ---------------------------------------------------------------- stage 3
    ablation = _feature_ablation(config, dev, folds) if config.get("features.ablation", True) else {}
    if ablation:
        write_json(run_dir / "features_ablation.json", ablation)

    # ---------------------------------------------------------------- stage 4
    families = [family for family in FAMILIES if family in config.get("models.families", [])]
    tuning_results, cv_results = {}, {}
    storage = config.path("reports") / "studies" / f"{run_id.replace('/', '-')}.db"
    for family in families:
        _log("tuning_started", run_id=run_id, stage=family)
        trials = config.get(f"tuning.family_trials.{family}", int(config.get("tuning.trials", 20)))
        if family == "dummy":
            tuning_results[family] = {"family": family, "best_params": {}, "trials_completed": 0,
                                      "objective": "not tuned (reference baseline)",
                                      "budget_exhausted": False}
        else:
            tuning_results[family] = tune_family(
                family, dev, folds, seed=int(config.get("tuning.sampler_seed", 42)), n_trials=int(trials),
                timeout=int(config.get("tuning.timeout_seconds_per_family", 600)), storage=storage,
                engineered=bool(config.get("features.engineered", True)), config=config.raw,
                n_jobs=int(config.get("models.n_jobs", 2)))
        write_json(run_dir / f"tuning/{family}.json", tuning_results[family])
        best_params = tuning_results[family].get("best_params", {})
        evidence = out_of_fold_evidence(
            dev, folds,
            lambda fold_seed, family=family, best_params=best_params: build_model(
                family, best_params, seed=fold_seed, engineered=bool(config.get("features.engineered", True)),
                config=config.raw, n_jobs=int(config.get("models.n_jobs", 2))),
            family=family, seed=config.seed)
        cv_results[family] = evidence["summary"]
        _persist_predictions(evidence["predictions"], run_dir / "predictions" / f"oof_{family}.csv")
        write_json(run_dir / f"metrics/cv_{family}.json", evidence["summary"])
        reporting.figure_confusion(evidence["summary"]["confusion"], figures / f"cv_confusion_{family}.png")
        _log("cv_completed", run_id=run_id, stage=family,
             duration_ms=int(1000 * evidence["summary"]["seconds"]))
    del balance

    # ---------------------------------------------------------------- stage 5
    comparison = _comparison_table(config, families, cv_results, tuning_results, dev)
    write_json(run_dir / "model_comparison.json", comparison)
    _persist_predictions(pd.DataFrame(comparison["rows"]), run_dir / "model_comparison.csv")
    reporting.write_text(run_dir / "model_comparison.md", _comparison_markdown(comparison))
    reporting.figure_comparison(comparison["rows"], figures / "model_comparison.png")
    champion = comparison["champion"]
    _log("champion_selected", run_id=run_id, stage=champion["family"])

    # ---------------------------------------------------------------- stage 6
    champion_family = champion["family"]
    best_params = tuning_results[champion_family].get("best_params", {})
    engineered_flag = bool(config.get("features.engineered", True))
    oof = pd.read_csv(run_dir / "predictions" / f"oof_{champion_family}.csv")
    dev_probabilities = [(group[["prob_low", "prob_medium", "prob_high"]].to_numpy(),
                          group["y_true"].to_numpy()) for _, group in oof.groupby("fold")]
    calibration_choice = choose_calibration_method(
        dev_probabilities, list(config.get("calibration.methods", ["identity", "temperature"])))
    base = fit_full_development(
        dev, lambda: build_model(champion_family, best_params, seed=config.seed, engineered=engineered_flag,
                                 config=config.raw, n_jobs=int(config.get("models.n_jobs", 2))),
        champion_family)
    calibrator = build_calibrator(calibration_choice["selected"])
    calib_labels = encode_labels(calibration_frame[TARGET])
    calibrator.fit(np.asarray(base["model"].predict_proba(calibration_frame), dtype=float), calib_labels)
    calibrated = CalibratedModel(base["model"], calibrator, family=champion_family,
                                 feature_names=features.feature_list(engineered_flag),
                                 engineered=engineered_flag)
    write_json(run_dir / "calibration.json", {
        "selection": calibration_choice,
        "fitted": calibrator.state(),
        "calibration_rows": int(len(calibration_frame)),
        "calibration_class_counts": _class_counts(calibration_frame),
    })

    # ---------------------------------------------------------------- stage 7
    evaluation_result = {}
    if evaluate_now:
        evaluation_result = _final_evaluation(config, calibrated, evaluation_frame, champion_family,
                                              manifest_meta, run_dir, figures)
        write_json(run_dir / "evaluation.json", evaluation_result)
    else:
        write_json(run_dir / "frozen.json", {"champion_family": champion_family,
                                             "best_params": best_params, "frozen": True})

    # ---------------------------------------------------------------- stage 8
    seeds_result = _seed_study(config, dev, champion_family, best_params, engineered_flag)
    write_json(run_dir / "seeds.json", seeds_result)

    ann_results = {}
    if "ann" in families and config.get("ann.ablations", True):
        ann_results = _ann_experiments(config, dev, folds, figures)
        write_json(run_dir / "ann_experiments.json", ann_results)
    elif "ann" in families:
        ann_results = {"skipped": "ann.ablations is false in this profile; smoke runs do not produce ablation evidence"}
        write_json(run_dir / "ann_experiments.json", ann_results)

    # ---------------------------------------------------------------- stage 9
    explanation = _explanations(config, calibrated, dev, folds, champion_family, best_params,
                                engineered_flag, run_dir, figures)
    write_json(run_dir / "explanation_summary.json",
               {key: value for key, value in explanation.items() if key != "values"})
    if "values" in explanation:
        np.savez_compressed(run_dir / "shap_values.npz",
                            values=np.asarray(explanation["values"]["values"], dtype=float),
                            base_values=np.asarray(explanation["values"]["base_values"], dtype=float),
                            probabilities=np.asarray(explanation["values"]["probabilities"], dtype=float))

    # --------------------------------------------------------------- stage 10
    version_dir = config.path("artifacts") / f"v2.0.0-{run_id}"
    selection_payload = {
        "rule": comparison["selection_rule"], "tie_rule": comparison["tie_rule"],
        "criterion": "mean development-fold macro F1",
        "champion": champion_family, "scores": {row["family"]: row["cv_macro_f1_mean"] for row in comparison["rows"]},
        "note": "selection used development evidence only; evaluation partition was not consulted",
    }
    manifest_payload = create_bundle(
        version_dir, model=calibrated, family=champion_family, params=best_params, run_id=run_id,
        dataset_sha256=dataset_sha, split_manifest_sha256=manifest_meta["manifest_sha256"],
        config_hash=config.hash, training_rows=len(dev), selection=selection_payload,
        evaluation={k: v for k, v in evaluation_result.items() if k in {"macro_f1", "accuracy", "log_loss",
                                                                        "rows", "partition"}},
        imputer=imputer, reference=reference, training_bounds=training_bounds, artifacts={})
    verify_bundle(version_dir)
    pointer = activate(config.path("artifacts"), version_dir)
    write_json(run_dir / "release.json", {"manifest": manifest_payload, "pointer": pointer})

    # --------------------------------------------------------------- stage 11
    monitoring = scenario_report(reference, dev, min_sample=int(config.get("monitoring.min_sample", 200)))
    write_json(run_dir / "monitoring_scenarios.json", monitoring)
    write_monitor_html(monitoring["stable_window"], run_dir / "monitoring_stable.html")
    write_monitor_html(monitoring["shifted_window"], run_dir / "monitoring_shifted.html")

    # --------------------------------------------------------------- stage 12
    tracking = _mlflow_log(config, run_id, comparison, champion, cv_results, tuning_results,
                           evaluation_result, ann_results, seeds_result, run_dir)
    write_json(run_dir / "tracking.json", tracking)

    # --------------------------------------------------------------- stage 13
    duration = time.time() - started_at
    evidence = {
        "run_id": run_id,
        "profile": config.profile,
        "schema_version": SCHEMA_VERSION,
        "started_utc": pd.Timestamp(started_at, unit="s", tz="UTC").isoformat(),
        "duration_seconds": round(duration, 2),
        "config": config.as_dict,
        "environment": environment_summary(),
        "dataset": {"path": "data/student_data.csv",
                    "sha256": dataset_sha, "rows": int(len(frame)), "class_counts": _class_counts(frame)},
        "split": manifest_meta,
        "champion": champion,
        "calibration": calibration_choice,
        "evaluation": evaluation_result,
        "seeds": seeds_result,
        "ann": {key: value for key, value in ann_results.items() if key != "learning_curves"},
        "tracking": tracking,
        "release": {"model_version": manifest_payload["model_version"], "path": str(version_dir.name)},
        "caveats": [
            "Labels are supplied and their generation method is unknown; this is retrospective classification.",
            "Public demos use synthetic inputs; no student records are stored or transmitted.",
            "Evaluation scores describe agreement with the supplied labels, not causal outcomes.",
            "Smoke-profile runs are wiring checks and never replace champion artifacts.",
        ],
    }
    write_json(run_dir / "evidence.json", evidence)
    reporting.write_text(config.path("reports") / "current_run.json",
                         json.dumps({"run_id": run_id, "profile": config.profile,
                                     "model_version": manifest_payload["model_version"],
                                     "champion": champion_family, "path": f"runs/{run_id}"},
                                    indent=2) + "\n")
    if config.profile == "full":
        # Narrative documents describe the full-profile evidence only; a smoke run must not
        # overwrite the data card or model card with 900-row fixture numbers.
        _write_docs(config, run_dir, evidence, comparison, champion, calibration_choice, evaluation_result,
                    explanation, ann_results, seeds_result, manifest_meta, leakage, ablation, monitoring)
    write_json(run_dir / "run_summary.json", {
        "run_id": run_id, "profile": config.profile, "duration_seconds": round(duration, 2),
        "champion": champion_family, "model_version": manifest_payload["model_version"],
        "cv_macro_f1": champion["cv_macro_f1_mean"], "evaluation_macro_f1": evaluation_result.get("macro_f1"),
        "artifacts": str(run_dir.relative_to(config.path("reports"))),
    })
    _log("run_completed", run_id=run_id, duration_ms=int(duration * 1000))
    return {"run_id": run_id, "run_dir": str(run_dir), "champion": champion,
            "evaluation": evaluation_result, "model_version": manifest_payload["model_version"],
            "comparison": comparison, "monitoring": monitoring, "tracking": tracking}


# ------------------------------------------------------------------ sub-stages
def _feature_ablation(config: Config, dev: pd.DataFrame, folds: list) -> dict:
    """Compare original inputs with the engineered set on identical folds."""
    families = [family for family in ("logistic_regression", "random_forest")
                if family in config.get("models.families", [])] or ["logistic_regression"]
    results = {}
    for family in families:
        entry = {}
        for enabled in (False, True):
            evidence = out_of_fold_evidence(
                dev, folds,
                lambda fold_seed, family=family, enabled=enabled: build_model(
                    family, {}, seed=fold_seed, engineered=enabled, config=config.raw,
                    n_jobs=int(config.get("models.n_jobs", 2))),
                family=family, seed=config.seed)
            entry["engineered" if enabled else "original_inputs"] = {
                "macro_f1_mean": evidence["summary"]["macro_f1"]["mean"],
                "macro_f1_std": evidence["summary"]["macro_f1"]["std"],
                "log_loss_mean": evidence["summary"]["log_loss"]["mean"],
            }
        improvement = (entry["engineered"]["macro_f1_mean"] - entry["original_inputs"]["macro_f1_mean"])
        entry["delta_macro_f1"] = float(improvement)
        entry["decision"] = ("retained on development evidence" if improvement > 0
                             else "kept as an explicit non-performance option; ablation recorded")
        results[family] = entry
    return {"protocol": "identical development folds, default parameters, 5-fold CV",
            "candidates": ENGINEERED_SPECS, "results": results,
            "note": "Unsuccessful ablations are kept so the decision is reviewable."}


def _comparison_table(config: Config, families: list[str], cv_results: dict, tuning_results: dict,
                      dev: pd.DataFrame) -> dict:
    rows = []
    for family in families:
        summary = cv_results.get(family, {})
        rows.append({
            "family": family,
            "label": FAMILY_LABELS.get(family, family),
            "cv_macro_f1_mean": summary.get("macro_f1", {}).get("mean"),
            "cv_macro_f1_std": summary.get("macro_f1", {}).get("std"),
            "cv_accuracy_mean": summary.get("accuracy", {}).get("mean"),
            "cv_accuracy_std": summary.get("accuracy", {}).get("std"),
            "cv_log_loss_mean": summary.get("log_loss", {}).get("mean"),
            "cv_log_loss_std": summary.get("log_loss", {}).get("std"),
            "folds": summary.get("folds"),
            "cv_seconds": summary.get("seconds"),
            "trials": tuning_results.get(family, {}).get("trials_completed"),
            "budget_exhausted": tuning_results.get(family, {}).get("budget_exhausted"),
            "simplicity_rank": SIMPLICITY.get(family, 99),
            "partition": "development CV (out-of-fold)",
            "rows": int(len(dev)),
        })
    ranked = sorted(rows, key=lambda row: (-(row["cv_macro_f1_mean"] or -1), row["simplicity_rank"],
                                           row["cv_seconds"] or 0))
    best_score = ranked[0]["cv_macro_f1_mean"] or 0
    contenders = [row for row in ranked
                  if row["cv_macro_f1_mean"] is not None and best_score - row["cv_macro_f1_mean"] <= TIE_TOLERANCE]
    champion = min(contenders, key=lambda row: (row["simplicity_rank"], row["cv_seconds"] or 0))
    champion["selected"] = True
    for position, row in enumerate(ranked, start=1):
        row["rank"] = position
        row.setdefault("selected", row["family"] == champion["family"])
    return {
        "rows": ranked,
        "champion": champion,
        "criterion": "mean macro F1 across development folds; descending",
        "tie_rule": (f"families within {TIE_TOLERANCE} macro F1 of the best are treated as tied and the "
                     "simpler, then faster, family wins"),
        "selection_rule": "highest development CV macro F1; ties resolved by simplicity then runtime",
        "partitions": {"cv": "development folds", "calibration": "reserved calibration rows",
                       "evaluation": "frozen evaluation rows, reported separately"},
        "note": "Folds are reused for selection, so CV means are selection estimates, not unbiased performance.",
    }


def _comparison_markdown(comparison: dict) -> str:
    rows = comparison["rows"]
    table = reporting.md_table(
        ["Rank", "Model", "CV macro F1 (mean ± SD)", "Accuracy", "Log loss", "Fit time (5 folds)", "Trials"],
        [[row["rank"], row["label"] + (" **(selected)**" if row["selected"] else ""),
          _fmt(row["cv_macro_f1_mean"], row["cv_macro_f1_std"]),
          _fmt(row["cv_accuracy_mean"], row["cv_accuracy_std"]),
          reporting.num(row["cv_log_loss_mean"]),
          f"{row['cv_seconds']}s" if row["cv_seconds"] else "n/a",
          row["trials"] if row["trials"] is not None else "n/a"] for row in rows])
    return f"""# Model comparison

All scores below are **development cross-validation** results recomputed from stored
out-of-fold predictions. The evaluation partition is not part of this table.

{table}

**Selection rule.** {comparison['selection_rule']}.

**Tie rule.** {comparison['tie_rule']}

**Champion.** `{comparison['champion']['family']}` ({comparison['champion']['label']}).

> Folds are reused for model selection, so these means are selection estimates.
> A standard deviation across folds is not a confidence interval.
"""


def _final_evaluation(config: Config, model: CalibratedModel, evaluation_frame: pd.DataFrame,
                      family: str, manifest_meta: dict, run_dir: Path, figures: Path) -> dict:
    labels = encode_labels(evaluation_frame[TARGET])
    raw = model.predict_proba_raw(evaluation_frame)
    calibrated_proba = model.predict_proba(evaluation_frame)
    predictions = calibrated_proba.argmax(axis=1)
    metrics = evaluation.classification_metrics(labels, predictions, calibrated_proba)
    confusion = evaluation.confusion_payload(labels, predictions,
                                             title=f"{FAMILY_LABELS.get(family, family)} — frozen evaluation",
                                             partition="evaluation")
    reporting.figure_confusion(confusion, figures / "evaluation_confusion.png")
    reporting.figure_reliability(calibration_report(raw, calibrated_proba, labels,
                                                    int(config.get("calibration.ece_bins", 10))),
                                 figures / "calibration_reliability.png")
    ci = evaluation.bootstrap_ci(labels, predictions, "macro_f1", 1000, config.seed)
    accuracy_ci = evaluation.bootstrap_ci(labels, predictions, "accuracy", 1000, config.seed)
    table = pd.DataFrame({
        "row_id": [f"eval-{index}" for index in range(len(evaluation_frame))],
        "y_true": labels, "y_pred": predictions,
        "prob_low": calibrated_proba[:, 0], "prob_medium": calibrated_proba[:, 1],
        "prob_high": calibrated_proba[:, 2],
    })
    _persist_predictions(table, run_dir / "predictions" / "evaluation_predictions.csv")
    legacy = _legacy_evaluation(evaluation_frame, labels)
    return {
        "partition": "evaluation",
        "rows": int(len(evaluation_frame)),
        "class_counts": _class_counts(evaluation_frame),
        "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
        "log_loss": metrics["log_loss"], "multiclass_brier": metrics["multiclass_brier"],
        "ece": metrics["ece"], "per_class": metrics["per_class"],
        "confusion": confusion,
        "bootstrap_macro_f1": ci, "bootstrap_accuracy": accuracy_ci,
        "calibration": {"method": model.calibrator.state()["method"],
                        "before_log_loss": float(evaluation.classification_metrics(
                            labels, raw.argmax(axis=1), raw)["log_loss"]),
                        "after_log_loss": metrics["log_loss"],
                        "before_ece": float(evaluation.classification_metrics(
                            labels, raw.argmax(axis=1), raw)["ece"]),
                        "after_ece": metrics["ece"]},
        "legacy_ann": legacy,
        "recomputed": evaluation.recompute_from_predictions(table),
        "manifest_sha256": manifest_meta["manifest_sha256"],
        "notes": ["Evaluation rows were frozen before model selection and were not used for tuning.",
                  "The legacy ANN may have seen some of these rows in its historical 70% training split; "
                  "its score here is not an independent estimate."],
    }


def _legacy_evaluation(evaluation_frame: pd.DataFrame, labels: np.ndarray) -> dict:
    try:
        from .legacy import LegacyAnnModel

        model_dir = Path(__file__).resolve().parents[1] / "models"
        legacy = LegacyAnnModel(model_dir)
        proba = legacy.predict_proba(evaluation_frame)
        metrics = evaluation.classification_metrics(labels, proba.argmax(axis=1), proba)
        return {"available": True, "metrics": metrics,
                "caveat": "Historical artifact; its training split may overlap this evaluation partition.",
                "calibrated": False}
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def _seed_study(config: Config, dev: pd.DataFrame, family: str, params: dict, engineered: bool) -> dict:
    """Repeated-seed study on one fixed development partition (labels never move)."""
    from sklearn.model_selection import train_test_split

    labels = encode_labels(dev[TARGET])
    train_idx, valid_idx = train_test_split(np.arange(len(dev)), test_size=0.15,
                                           random_state=config.seed, stratify=labels)
    families = [family] + (["ann"] if family != "ann" else [])
    output = {"partition": "fixed 85/15 split of the development partition", "rows_train": int(len(train_idx)),
              "rows_valid": int(len(valid_idx)), "seeds": list(config.seeds), "results": {}}
    for target_family in families:
        entries = []
        for seed in config.seeds:
            try:
                model = build_model(target_family, params if target_family == family else {},
                                    seed=int(seed), engineered=engineered, config=config.raw,
                                    n_jobs=int(config.get("models.n_jobs", 2)))
                started = time.perf_counter()
                model.fit(dev.iloc[train_idx], labels[train_idx])
                elapsed = time.perf_counter() - started
                proba = np.asarray(model.predict_proba(dev.iloc[valid_idx]), dtype=float)
                metrics = evaluation.classification_metrics(labels[valid_idx], proba.argmax(axis=1), proba)
                entries.append({"seed": int(seed), "status": "completed", "seconds": round(elapsed, 2),
                                "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                                "log_loss": metrics["log_loss"]})
            except Exception as exc:
                entries.append({"seed": int(seed), "status": "failed",
                                "error": f"{type(exc).__name__}: {exc}"})
        scores = [entry["macro_f1"] for entry in entries if entry["status"] == "completed"]
        output["results"][target_family] = {
            "runs": entries,
            "summary": evaluation.mean_std(scores),
            "deployment_seed": config.seed,
            "rule": "the deployment seed is predeclared (config.seed) and is not the luckiest seed",
            "tolerance": "same-seed runs are expected to agree closely on CPU; exact bitwise equality is not promised",
        }
    return output


def _ann_experiments(config: Config, dev: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]],
                     figures: Path) -> dict:
    """Controlled architecture / batch-norm / dropout / optimizer ablations on dev fold 0."""
    train_idx, valid_idx = folds[0]
    train_frame, valid_frame = dev.iloc[train_idx], dev.iloc[valid_idx]
    train_labels, valid_labels = encode_labels(train_frame[TARGET]), encode_labels(valid_frame[TARGET])
    ann_cfg = config.get("ann", {}) or {}
    architectures = [tuple(widths) for widths in ann_cfg.get("architectures", [[32, 16], [64, 32], [128, 64, 32]])]
    base_params = {"dropout": ann_cfg.get("dropout", 0.15), "optimizer": ann_cfg.get("optimizer", "adam"),
                   "learning_rate": ann_cfg.get("learning_rate", 0.001), "batch_norm": False}

    runs: list[dict] = []

    def run(label: str, params: dict, family: str = "ann") -> dict:
        merged = {**base_params, **params}
        model = build_model(family, merged, seed=config.seed, engineered=True, config=config.raw,
                            n_jobs=int(config.get("models.n_jobs", 2)))
        started = time.perf_counter()
        model.fit(train_frame, train_labels)
        elapsed = time.perf_counter() - started
        proba = np.asarray(model.predict_proba(valid_frame), dtype=float)
        metrics = evaluation.classification_metrics(valid_labels, proba.argmax(axis=1), proba)
        record = {
            "run": label, "params": {key: (list(value) if isinstance(value, tuple) else value)
                                     for key, value in merged.items()},
            "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "log_loss": metrics["log_loss"], "seconds": round(elapsed, 2),
            "epochs_trained": getattr(model, "epochs_trained_", None),
            "best_epoch": getattr(model, "best_epoch_", None),
            "stopping_reason": getattr(model, "stopping_reason_", None),
            "history": getattr(model, "history_", {}),
            "train_rows": int(len(train_frame)), "valid_rows": int(len(valid_frame)),
            "fold": 0, "partition": "development fold 0",
        }
        runs.append(record)
        return record

    architecture_runs = [run(f"architecture={'-'.join(map(str, widths))}", {"widths": widths})
                         for widths in architectures]
    best = max(architecture_runs, key=lambda item: item["macro_f1"])
    best_widths = tuple(best["params"]["widths"])
    batchnorm_runs = [run(f"batchnorm={flag}", {"widths": best_widths, "batch_norm": flag})
                      for flag in (False, True)]
    dropout_runs = [run(f"dropout={rate}", {"widths": best_widths, "dropout": rate})
                    for rate in (0.0, 0.1, 0.2, 0.3)]
    optimizer_runs = [run(f"optimizer={opt}", {"widths": best_widths, "optimizer": opt})
                      for opt in ("adam", "sgd", "rmsprop")]
    curves = [{"fold": 0, "history": item["history"], "best_epoch": item["best_epoch"],
               "label": item["run"]} for item in architecture_runs]
    reporting.figure_learning_curves(curves, figures / "ann_learning_curves.png",
                                     "ANN ablation learning curves (development fold 0)")

    def best_of(items: list[dict]) -> dict:
        return max(items, key=lambda item: item["macro_f1"])

    diagnosis = []
    for item in runs:
        history = item["history"]
        if not history or "val_loss" not in history:
            continue
        best_index = int(np.argmin(history["val_loss"]))
        train_loss = history["loss"][best_index]
        val_loss = history["val_loss"][best_index]
        gap = val_loss - train_loss
        if gap > 0.02:
            label = "validation gap (overfitting signal)"
        elif train_loss > 0.9:
            label = "high training loss (optimisation/capacity signal)"
        else:
            label = "no material gap at the selected epoch"
        diagnosis.append({"run": item["run"], "train_loss_at_best": round(train_loss, 4),
                          "val_loss_at_best": round(val_loss, 4), "gap": round(gap, 4),
                          "epochs": item["epochs_trained"], "diagnosis": label})
    return {
        "protocol": ("Controlled single-fold ablations on development fold 0 with fixed partitions; "
                     "each configuration rebuilds preprocessing and weights independently."),
        "architectures": architecture_runs, "best_architecture": list(best_widths),
        "batchnorm": batchnorm_runs, "dropout": dropout_runs, "optimizers": optimizer_runs,
        "best_architecture_run": best["run"],
        "best_batchnorm": best_of(batchnorm_runs)["run"],
        "best_dropout": best_of(dropout_runs)["run"],
        "best_optimizer": best_of(optimizer_runs)["run"],
        "conclusions": {
            "architecture": _versus(architecture_runs),
            "batch_norm": _versus(batchnorm_runs),
            "dropout": _versus(dropout_runs),
            "optimizer": _versus(optimizer_runs),
        },
        "diagnosis": diagnosis,
        "learning_curves": [{"run": item["run"], "points": len(item["history"].get("loss", []))} for item in runs],
        "limits": ["Single development fold: differences smaller than fold noise are not interpretable.",
                   "No claim that the network eliminates overfitting."],
    }


def _versus(runs: list[dict]) -> dict:
    best = max(runs, key=lambda item: item["macro_f1"])
    worst = min(runs, key=lambda item: item["macro_f1"])
    return {"best": best["run"], "best_macro_f1": round(best["macro_f1"], 4),
            "worst": worst["run"], "worst_macro_f1": round(worst["macro_f1"], 4),
            "spread": round(best["macro_f1"] - worst["macro_f1"], 4)}


def _explanations(config: Config, model: CalibratedModel, dev: pd.DataFrame, folds: list,
                  family: str, params: dict, engineered: bool, run_dir: Path, figures: Path) -> dict:
    background = background_sample(dev, int(config.get("explain.background_samples", 200)), config.seed)
    sample = dev.sample(n=min(40, len(dev)), random_state=config.seed)
    values = shap_explanations(model, sample, background, max_rows=len(sample), seed=config.seed)
    values["model_version"] = "pending-bundle"
    reporting.figure_shap_global(values["global_mean_abs"], figures / "shap_global.png")
    _persist_predictions(pd.DataFrame(shuffle_shap(values)), run_dir / "shap_local_values.csv")

    train_idx, valid_idx = folds[0]
    fold_model = build_model(family, params, seed=config.seed, engineered=engineered, config=config.raw,
                             n_jobs=int(config.get("models.n_jobs", 2)))
    fold_model.fit(dev.iloc[train_idx], encode_labels(dev.iloc[train_idx][TARGET]))
    importance = permutation_table(fold_model, dev.iloc[valid_idx],
                                   encode_labels(dev.iloc[valid_idx][TARGET]),
                                   repeats=int(config.get("explain.permutation_repeats", 10)),
                                   seed=config.seed)
    write_json(run_dir / "permutation_importance.json", importance)
    reporting.figure_importance(importance["table"], figures / "permutation_importance.png")

    local_examples = []
    for index, row_index in enumerate(sample.index[:3]):
        local = local_explanation(model, values, index, top_k=int(config.get("explain.top_factors", 5)))
        local["row"] = f"example-{index + 1}"
        local_examples.append(local)
    return {"values": values, "permutation": importance, "local_examples": local_examples,
            "background": {"rows": int(len(background)), "sampling": "uniform sample of development rows",
                           "seed": config.seed},
            "explainer": values["explainer"], "output_units": values["output_units"],
            "additivity_max_abs_error": values["additivity_max_abs_error"]}


def _mlflow_log(config: Config, run_id: str, comparison: dict, champion: dict, cv_results: dict,
                tuning_results: dict, evaluation_result: dict, ann_results: dict, seeds_result: dict,
                run_dir: Path) -> dict:
    if not config.get("tracking.mlflow", False):
        return {"status": "disabled", "reason": "tracking.mlflow is false"}
    try:
        import mlflow

        uri = f"sqlite:///{(config.path('reports') / 'mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(str(config.get("tracking.experiment", "student-performance-ann")))
        with mlflow.start_run(run_name=run_id) as active:
            mlflow.log_params({
                "profile": config.profile, "champion": champion["family"],
                "cv_folds": int(config.get("cv.folds", 5)), "seed": config.seed,
                "config_hash": config.hash, "calibration": evaluation_result.get("calibration", {}).get("method", "n/a"),
            })
            mlflow.log_metrics({
                "cv_macro_f1": float(champion["cv_macro_f1_mean"] or 0.0),
                "cv_accuracy": float(champion["cv_accuracy_mean"] or 0.0),
                "evaluation_macro_f1": float(evaluation_result.get("macro_f1") or 0.0),
                "evaluation_accuracy": float(evaluation_result.get("accuracy") or 0.0),
                "evaluation_log_loss": float(evaluation_result.get("log_loss") or 0.0),
            })
            for family, summary in cv_results.items():
                value = summary.get("macro_f1", {}).get("mean")
                if value is not None:
                    mlflow.log_metric(f"cv_macro_f1_{family}", float(value))
            mlflow.log_artifact(str(run_dir / "model_comparison.json"))
            if (run_dir / "evaluation.json").exists():
                mlflow.log_artifact(str(run_dir / "evaluation.json"))
            mlflow.set_tags({"run_id": run_id, "profile": config.profile})
            return {"status": "logged", "tracking_uri": uri, "mlflow_run_id": active.info.run_id,
                    "experiment": str(config.get("tracking.experiment"))}
    except Exception as exc:
        _log("tracking_failed", run_id=run_id)
        return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                "note": "run evidence is still on disk; no experiment is marked complete by tracking"}


def _write_docs(config: Config, run_dir: Path, evidence: dict, comparison: dict, champion: dict,
                calibration_choice: dict, evaluation_result: dict, explanation: dict, ann_results: dict,
                seeds_result: dict, manifest_meta: dict, leakage: dict, ablation: dict,
                monitoring: dict) -> None:
    docs = Path(__file__).resolve().parents[1] / "docs"
    reports = config.path("reports")
    dataset = evidence["dataset"]

    data_card = f"""# Data card

**Dataset.** `data/student_data.csv`, sha256 `{dataset['sha256']}` · {dataset['rows']:,} rows.
Versioned with DVC (`data/student_data.csv.dvc`); the raw file is never rewritten.

**Grain.** One row per student record. No time or term column is present.
**Target.** `{TARGET}` with fixed class order `{', '.join(LABELS)}`. The label-generation
process is **not documented** in the supplied material; treat provenance as unknown.
**Prediction time.** End of the current reporting period. `internal_assessment_score` is a
same-period measure, so this is retrospective classification, not early warning.

## Class balance

{reporting.md_table(["Class", "Rows", "Share"], [[label, f"{dataset['class_counts'][label]:,}",
   f"{100 * dataset['class_counts'][label] / dataset['rows']:.2f}%"] for label in LABELS])}

## Features

{reporting.md_table(["Feature", "Unit", "Domain", "Group"],
   [[name, BY_NAME[name].unit, f"{BY_NAME[name].minimum:g}–{BY_NAME[name].maximum:g}",
     BY_NAME[name].group] for name in FEATURE_NAMES])}

## Split and leakage

* Strategy: {manifest_meta['strategy']} → {manifest_meta['policy_used']}
* Rows: {manifest_meta['partition_counts']} · folds: {manifest_meta['folds']} · seed {manifest_meta['seed']}
* Manifest sha256: `{manifest_meta['manifest_sha256']}`
* Duplicate groups crossing partitions: {manifest_meta['group_overlap']['groups_crossing_partitions']}
* Critical leakage findings: {len(leakage['critical'])}

## Known limitations

* Labels may be synthetic or rule-generated; this was not verifiable from the repository.
* No repeated-student identifier exists, so longitudinal dependence cannot be modelled.
* Class meanings are ordinal-sounding, but the models treat them as nominal.
* Predictions must not be used for consequential decisions about a person.
"""
    reporting.write_text(docs / "data_card.md", data_card)

    seed_summary = seeds_result["results"].get(champion["family"], {}).get("summary", {})
    model_card = f"""# Model card — {evidence['release']['model_version']}

**Family.** {FAMILY_LABELS.get(champion['family'], champion['family'])} (`{champion['family']}`)
**Selected on.** {comparison['selection_rule']}
**Calibration.** {calibration_choice['selected']} — {json.dumps(calibration_choice['candidates'])}
**Training rows.** {evidence['split']['partition_counts'].get('dev')} (development partition only)

## Development evidence

| Metric | Cross-validated (development) |
| --- | --- |
| Macro F1 | {reporting.num(champion['cv_macro_f1_mean'])} ± {reporting.num(champion['cv_macro_f1_std'])} |
| Accuracy | {reporting.num(champion['cv_accuracy_mean'])} ± {reporting.num(champion['cv_accuracy_std'])} |
| Log loss | {reporting.num(champion['cv_log_loss_mean'])} |

Repeated-seed summary (fixed partition, {len(seeds_result['seeds'])} seeds):
macro F1 {reporting.num(seed_summary.get('mean'))} ± {reporting.num(seed_summary.get('std'))}.

## Frozen evaluation

{reporting.md_table(["Metric", "Value"], [
    ["Macro F1", reporting.num(evaluation_result.get('macro_f1'))],
    ["Accuracy", reporting.num(evaluation_result.get('accuracy'))],
    ["Log loss", reporting.num(evaluation_result.get('log_loss'))],
    ["Multiclass Brier", reporting.num(evaluation_result.get('multiclass_brier'))],
    ["ECE", reporting.num(evaluation_result.get('ece'))],
    ["Rows", evaluation_result.get('rows')],
])}

## Intended use

Educational prototype: exploring how tabular features relate to a supplied performance
category. Not for admissions, streaming, discipline, scholarship or any consequential
student decision.

## Limitations

* Metrics describe agreement with supplied labels, not causal student outcomes.
* Calibration was fitted on a separate 15% partition; the score remains a model output.
* Explanations are SHAP associations in probability units, not causes.
* The evaluation partition is frozen but the dataset itself was inspected during development.
"""
    reporting.write_text(docs / "model_card.md", model_card)

    comparison_md = (run_dir / "model_comparison.md").read_text(encoding="utf-8")
    reporting.write_text(reports / "model_comparison.md", comparison_md)

    errors = _error_analysis(run_dir, champion)
    reporting.write_text(reports / "error_analysis.md", errors)

    if ann_results:
        reporting.write_text(reports / "ann_analysis.md", _ann_markdown(ann_results, champion))

    evaluation_md = f"""# Evaluation report (v2)

Partition: frozen `evaluation` rows ({evaluation_result.get('rows')}).
Model: `{evidence['release']['model_version']}` · family `{champion['family']}`
Split manifest: `{manifest_meta['manifest_sha256']}`

{reporting.md_table(["Metric", "Value"], [
    ["Macro F1", reporting.num(evaluation_result.get('macro_f1'))],
    ["Accuracy", reporting.num(evaluation_result.get('accuracy'))],
    ["Log loss", reporting.num(evaluation_result.get('log_loss'))],
    ["ECE", reporting.num(evaluation_result.get('ece'))],
    ["95% bootstrap interval (macro F1)", f"{reporting.num(evaluation_result.get('bootstrap_macro_f1',{}).get('lower'))} – {reporting.num(evaluation_result.get('bootstrap_macro_f1',{}).get('upper'))}"],
])}

## Per class

{reporting.md_table(["Class", "Precision", "Recall", "F1", "Support"],
   [[label, reporting.num(stats['precision']), reporting.num(stats['recall']),
     reporting.num(stats['f1']), stats['support']]
    for label, stats in evaluation_result.get('per_class', {}).items()])}

## Legacy ANN reference

{evaluation_result.get('legacy_ann', {}).get('caveat', 'not available')}
{reporting.md_table(["Metric", "Legacy ANN"], [
    ["Macro F1", reporting.num(evaluation_result.get('legacy_ann', {}).get('metrics', {}).get('macro_f1'))],
    ["Accuracy", reporting.num(evaluation_result.get('legacy_ann', {}).get('metrics', {}).get('accuracy'))],
]) if evaluation_result.get('legacy_ann', {}).get('available') else ''}

> The legacy artifact may have seen some of these rows during its historical training split.
> Its numbers are context, not a clean comparison.

## Calibration

Before → after log loss: {reporting.num(evaluation_result.get('calibration', {}).get('before_log_loss'))} →
{reporting.num(evaluation_result.get('calibration', {}).get('after_log_loss'))}. ECE
{reporting.num(evaluation_result.get('calibration', {}).get('before_ece'))} →
{reporting.num(evaluation_result.get('calibration', {}).get('after_ece'))}.
"""
    reporting.write_text(reports / "evaluation_report_v2.md", evaluation_md)

    reporting.write_text(reports / "drift_monitoring.md", f"""# Drift monitoring

Reference profile: development partition ({monitoring['reference_rows']} rows, 10 quantile bins, PSI).

| Window | Status | Rows |
| --- | --- | --- |
| Stable synthetic window | {monitoring['stable_window']['status']} | {monitoring['stable_window']['rows']} |
| Shifted synthetic window | {monitoring['shifted_window']['status']} | {monitoring['shifted_window']['rows']} |
| Too-small window | {monitoring['insufficient_window']['status']} | {monitoring['insufficient_window']['rows']} |

Thresholds: PSI warn ≥ 0.10, alert ≥ 0.25, minimum window 200 rows.
A drift signal is not proof of lost accuracy; outcome labels are required for that.
""")

    reporting.write_text(reports / "feature_engineering.md", f"""# Feature engineering

{reporting.md_table(["Feature", "Formula", "Rationale"], [[spec['name'], f"`{spec['formula']}`", spec['rationale']]
                                                        for spec in ENGINEERED_SPECS])}

## Ablation on identical development folds

{json.dumps(ablation, indent=2) if ablation else 'Ablation disabled in this profile.'}
""")


def _error_analysis(run_dir: Path, champion: dict) -> str:
    path = run_dir / "predictions" / f"oof_{champion['family']}.csv"
    if not path.exists():
        return "# Error analysis\n\nNo out-of-fold predictions were stored for this run.\n"
    frame = pd.read_csv(path)
    misclassified = frame[frame["y_true"] != frame["y_pred"]]
    channel = misclassified.groupby(["y_true", "y_pred"]).size().sort_values(ascending=False)
    medium = int(((frame["y_true"] == 1) & (frame["y_pred"] != 1)).sum())
    medium_total = int((frame["y_true"] == 1).sum())
    confident_wrong = int((misclassified["confidence"] >= 0.8).sum())
    confidence_correct = frame[frame["y_true"] == frame["y_pred"]]["confidence"].mean()
    confidence_wrong = misclassified["confidence"].mean() if len(misclassified) else float("nan")
    pairs = reporting.md_table(["True class", "Predicted", "Rows"],
                               [[LABELS[int(a)], LABELS[int(b)], count] for (a, b), count in list(channel.items())[:10]])
    return f"""# Error analysis (development out-of-fold predictions)

Model: `{champion['family']}` · rows: {len(frame):,} · misclassified: {len(misclassified):,}
({100 * len(misclassified) / max(len(frame), 1):.2f}% of development rows).

{pairs}

* Medium-class recall: {100 * (1 - medium / max(medium_total, 1)):.2f}% ({medium} of {medium_total} Medium rows misclassified).
* Mean confidence on correct rows: {confidence_correct:.3f}; on wrong rows: {confidence_wrong:.3f}.
* {confident_wrong} wrong predictions had confidence ≥ 0.80 — confidence alone does not identify errors.
* Mistakes concentrate on the Low/Medium and Medium/High boundaries, which is expected when the
  label is a three-way discretisation of continuous attainment.

Observed associations only. These slices are descriptive and were not used to change the model
after freezing; any later change is a new experiment with a new run id.
"""


def _ann_markdown(ann_results: dict, champion: dict) -> str:
    if "architectures" not in ann_results:
        return ("# ANN analysis\n\nAblation evidence was not produced by this profile.\n\n"
                f"{ann_results.get('skipped', 'ann.ablations is disabled')}\n\n"
                "Run `python -m student_performance.cli benchmark --config configs/full.yaml` "
                "to produce architecture, batch-normalisation, dropout and optimizer ablations.\n")
    arch = reporting.md_table(
        ["Configuration", "Macro F1", "Accuracy", "Epochs", "Best epoch", "Seconds"],
        [[item["run"], reporting.num(item["macro_f1"]), reporting.num(item["accuracy"]),
          item["epochs_trained"], item["best_epoch"], item["seconds"]] for item in ann_results["architectures"]])
    bn = reporting.md_table(
        ["Configuration", "Macro F1", "Accuracy", "Epochs"],
        [[item["run"], reporting.num(item["macro_f1"]), reporting.num(item["accuracy"]),
          item["epochs_trained"]] for item in ann_results["batchnorm"]])
    dropout = reporting.md_table(
        ["Configuration", "Macro F1", "Accuracy", "Epochs"],
        [[item["run"], reporting.num(item["macro_f1"]), reporting.num(item["accuracy"]),
          item["epochs_trained"]] for item in ann_results["dropout"]])
    optimizers = reporting.md_table(
        ["Configuration", "Macro F1", "Accuracy", "Epochs", "Stopping"],
        [[item["run"], reporting.num(item["macro_f1"]), reporting.num(item["accuracy"]),
          item["epochs_trained"], item["stopping_reason"]] for item in ann_results["optimizers"]])
    diagnosis = reporting.md_table(
        ["Run", "Train loss at best", "Validation loss at best", "Gap", "Diagnosis"],
        [[item["run"], item["train_loss_at_best"], item["val_loss_at_best"], item["gap"], item["diagnosis"]]
         for item in ann_results["diagnosis"]])
    return f"""# ANN analysis

Protocol: {ann_results['protocol']}

## Architectures (upgrade 21)

{arch}

Best architecture in this ablation: **{ann_results['best_architecture']}**
({ann_results['conclusions']['architecture']['best_macro_f1']} macro F1 on fold 0).

## Batch normalisation (upgrade 22)

{bn}

{ann_results['conclusions']['batch_norm']} — a matched architecture was used, so any difference
is attributable to normalisation only. Inference uses the saved running statistics.

## Dropout (upgrade 23)

{dropout}

{ann_results['conclusions']['dropout']} — dropout is disabled at inference; only training is stochastic.

## Optimizers (upgrade 25)

{optimizers}

{ann_results['conclusions']['optimizer']} — each optimizer got the same epoch and patience budget.

## Learning curves and over/underfitting (upgrades 26-27)

Curves: `reports/runs/*/figures/ann_learning_curves.png`, generated from stored per-epoch histories.

{diagnosis}

Conclusions are limited to a single development fold. Nothing here establishes that the network
eliminates overfitting, and the champion in this run is `{champion['family']}`.
"""
