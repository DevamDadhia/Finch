import json
from datetime import datetime
from pathlib import Path


ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def validate_experiment_results(experiment_results: dict) -> dict:
    import math
    import re

    results = experiment_results.get("results", [])
    best = experiment_results.get("best_metrics", {})
    best_name = experiment_results.get("best_model_name")

    if not results or not best:
        raise ValueError("Missing experiment results for validation.")

    checks = {}
    warnings = []

    highest_cv = max(results, key=lambda item: item["cv_f1_mean"])
    checks["best_model_selection"] = highest_cv["model"] == best_name

    metrics = [
        "cv_f1_mean", "cv_f1_std", "test_accuracy",
        "test_precision", "test_recall", "test_f1_score",
        "test_roc_auc"
    ]

    checks["metric_validity"] = all(
        isinstance(best.get(metric), (int, float))
        and math.isfinite(best[metric])
        and 0 <= best[metric] <= 1
        for metric in metrics
    )

    gap = abs(best["cv_f1_mean"] - best["test_f1_score"])

    if gap > 0.15:
        warnings.append(f"Large CV-to-test F1 difference: {gap:.4f}")

    fingerprint = experiment_results.get("dataset_fingerprint", {})
    sha256 = fingerprint.get("sha256", "")

    checks["dataset_fingerprint_exists"] = bool(sha256)

    checks["dataset_fingerprint_valid"] = bool(
        re.fullmatch(r"[a-fA-F0-9]{64}", sha256)
    )

    if not checks["dataset_fingerprint_exists"]:
        warnings.append("Dataset fingerprint is missing.")
    elif not checks["dataset_fingerprint_valid"]:
        warnings.append("Dataset fingerprint is not a valid SHA-256 hash.")

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "warnings": warnings
    }

def generate_research_report(
    experiment_results: dict,
    dataset_rows: int = None
) -> dict:

    results = experiment_results.get("results", [])

    if not results:
        raise ValueError("No experiment results available.")

    best = experiment_results["best_metrics"]
    optimization = experiment_results.get("optimization", {})
    leakage_analysis = experiment_results.get("leakage_analysis", {})
    data_quality = experiment_results.get("data_quality", {})
    validation = validate_experiment_results(experiment_results)

    report = {
        "validation": validation,
        "generated_at": datetime.now().isoformat(),
        "dataset_rows": dataset_rows,
        "best_model": experiment_results["best_model_name"],
        "performance": {
            "cross_validation_f1": best["cv_f1_mean"],
            "cross_validation_std": best["cv_f1_std"],
            "test_accuracy": best["test_accuracy"],
            "test_precision": best["test_precision"],
            "test_recall": best["test_recall"],
            "test_f1": best["test_f1_score"],
            "test_roc_auc": best["test_roc_auc"]
        },
        "model_comparison": results,
        "optimization": optimization,
        "reproducibility": experiment_results.get("reproducibility", {}),
        "dataset_fingerprint": experiment_results.get("dataset_fingerprint", {}),
        "leakage_analysis": leakage_analysis,
        "data_quality": data_quality,
        "findings": [],
        "limitations": [],
        "recommendation": ""
    }

    report["findings"].append(
        f"{experiment_results['best_model_name']} achieved the highest "
        f"cross-validation F1-score of {best['cv_f1_mean']:.4f}."
    )

    report["findings"].append(
        f"Its holdout test F1-score was {best['test_f1_score']:.4f}."
    )


    stability = best.get("cv_stability", "Not assessed")

    report["findings"].append(
        f"The selected model's cross-validation stability was: {stability} "
        f"(CV standard deviation: {best['cv_f1_std']:.4f})."
    )


    report["findings"].append("Cross-validation stability comparison:")

    for model_result in results:
        report["findings"].append(
            f"{model_result['model']}: "
            f"{model_result.get('cv_stability', 'Not assessed')} "
            f"(CV standard deviation: "
            f"{model_result.get('cv_f1_std', 0):.4f})."
        )

    if dataset_rows is not None:
        report["findings"].append(
            f"The experiment used {dataset_rows:,} dataset records."
        )


    fingerprint = experiment_results.get("dataset_fingerprint", {})

    if fingerprint.get("sha256"):
        report["findings"].append(
            "The dataset was identified using a SHA-256 fingerprint "
            f"({fingerprint['sha256']})."
        )


    quality = experiment_results.get("data_quality", {})

    if quality.get("duplicate_rows", 0) > 0:
        report["findings"].append(
            f"Data quality review identified "
            f"{quality['duplicate_rows']} duplicate rows. "
            "Review duplicates before relying on model performance."
        )

    if quality.get("high_missing_columns"):
        report["findings"].append(
            "High missing-value levels were detected in: "
            f"{', '.join(quality['high_missing_columns'])}. "
            "Review the missing-data treatment."
        )

    target_analysis = quality.get("target_analysis", {})

    if target_analysis.get("imbalanced"):
        report["findings"].append(
            "The target classes are imbalanced. "
            "Precision, recall and F1-score should be considered "
            "alongside accuracy."
        )

    for model_name, details in optimization.items():
        report["findings"].append(
            f"Optuna optimized {model_name.replace('_', ' ')} "
            f"using {details['trials']} trials. "
            f"Best optimization CV F1: {details['best_cv_f1']:.4f}."
        )

    if dataset_rows is not None:
        report["limitations"].append(
            f"The dataset contains {dataset_rows:,} records. "
            "Performance should be validated on independent data."
        )

    report["limitations"].append(
        "Results are based on one holdout split and five-fold cross-validation."
    )

    report["limitations"].append(
        "Hyperparameter optimization was performed using the training data."
    )

    report["recommendation"] = (
        f"Select {experiment_results['best_model_name']} as the current "
        "candidate model. Further validation on an independent dataset "
        "is recommended before production use."
    )

    return report


def format_research_report(report: dict) -> str:

    lines = [
        "FINCH - ML RESEARCH REPORT",
        "=" * 40,
        f"Generated: {report['generated_at']}",
        f"Dataset records: {report['dataset_rows']}",
        f"Selected Model: {report['best_model']}",
        "",
        "PERFORMANCE",
        "-" * 40
    ]

    for metric, value in report["performance"].items():
        lines.append(f"{metric}: {value}")

    lines.extend(["", "OPTUNA OPTIMIZATION", "-" * 40])

    for model_name, details in report["optimization"].items():
        lines.append(f"Model: {model_name}")
        lines.append(f"Trials: {details['trials']}")
        lines.append(f"Best CV F1: {details['best_cv_f1']}")
        lines.append(
            f"Best parameters: {json.dumps(details['best_params'])}"
        )
        lines.append("")

    lines.extend([
        "",
        "RESEARCH VALIDATION",
        "-" * 40,
        f"Validation passed: {report['validation']['passed']}"
    ])

    for check, passed in report["validation"]["checks"].items():
        lines.append(f"{check}: {'PASS' if passed else 'FAIL'}")

    for warning in report["validation"]["warnings"]:
        lines.append(f"WARNING: {warning}")

    reproducibility = report.get("reproducibility", {})

    lines.extend([
        "",
        "EXPERIMENT REPRODUCIBILITY",
        "-" * 40,
        f"Random seed: {reproducibility.get('random_seed', 'Not recorded')}",
        f"CV folds: {reproducibility.get('cv_folds', 'Not recorded')}",
        f"CV strategy: {reproducibility.get('cv_strategy', 'Not recorded')}",
        f"Optuna trials per model: {reproducibility.get('optuna_trials_per_model', 'Not recorded')}",
        f"Optimization sampler: {reproducibility.get('optimization_sampler', 'Not recorded')}",
        ""
    ])

    fingerprint = report.get("dataset_fingerprint", {})

    lines.extend([
        "",
        "DATASET FINGERPRINT",
        "-" * 40,
        f"File: {fingerprint.get('file_name', 'Not recorded')}",
        f"Size: {fingerprint.get('file_size_bytes', 'Not recorded')} bytes",
        f"SHA-256: {fingerprint.get('sha256', 'Not recorded')}",
        ""
    ])

    lines.extend(["", "FINDINGS", "-" * 40])

    quality = report.get("data_quality", {})

    lines.extend([
        "",
        "DATA QUALITY ASSESSMENT",
        "-" * 40,
        f"Total rows: {quality.get('total_rows', 'Not analyzed')}",
        f"Total columns: {quality.get('total_columns', 'Not analyzed')}",
        f"Duplicate rows: {quality.get('duplicate_rows', 'Not analyzed')}",
        f"High missing-value columns: {quality.get('high_missing_columns', [])}",
        f"Target analysis: {quality.get('target_analysis', 'Not analyzed')}",
        "",
        "Quality warnings:",
        *(
            [f"- {warning}" for warning in quality.get("quality_warnings", [])]
            or ["- No significant data quality warnings."]
        ),
        ""
    ])

    leakage = report.get("leakage_analysis", {})

    lines.extend([
        "",
        "DATA LEAKAGE ANALYSIS",
        "-" * 40,
        f"Potential leakage detected: {leakage.get('potential_leakage_detected', 'Not analyzed')}",
        f"Identifier columns: {leakage.get('identifier_columns', [])}",
        f"Suspicious columns: {leakage.get('suspicious_columns', [])}",
        f"Duplicate target columns: {leakage.get('duplicate_target_columns', [])}",
        ""
    ])

    for finding in report["findings"]:
        lines.append(f"- {finding}")

    lines.extend(["", "LIMITATIONS", "-" * 40])

    for limitation in report["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "RECOMMENDATION",
        "-" * 40,
        report["recommendation"]
    ])

    return "\n".join(lines)


def save_research_artifacts(
    experiment_results: dict,
    report: dict
) -> dict:

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    report_path = ARTIFACT_DIR / f"research_report_{timestamp}.txt"
    results_path = ARTIFACT_DIR / f"experiment_results_{timestamp}.json"

    report_path.write_text(
        format_research_report(report),
        encoding="utf-8"
    )

    serializable_results = {
        "best_model": experiment_results["best_model_name"],
        "results": experiment_results["results"],
        "optimization": experiment_results.get("optimization", {}),
        "reproducibility": experiment_results.get("reproducibility", {}),
        "dataset_fingerprint": experiment_results.get("dataset_fingerprint", {}),
        "evaluation_plots": experiment_results.get("evaluation_paths", {}),
        "leakage_analysis": experiment_results.get("leakage_analysis", {}),
        "data_quality": experiment_results.get("data_quality", {})
    }

    results_path.write_text(
        json.dumps(serializable_results, indent=4),
        encoding="utf-8"
    )

    return {
        "report_path": str(report_path.resolve()),
        "results_path": str(results_path.resolve())
    }
