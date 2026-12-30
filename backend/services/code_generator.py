"""Finch exports. From the project root run python code_generator.py --install.
The installer validates all expected source sections and backs up changed files.
"""
import ast
import json
import shutil
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "exports"


def functions(path):
    source = path.read_text(encoding="utf-8-sig")
    return {n.name: ast.get_source_segment(source, n)
            for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}


def tuning(source):
    """Reuse the actual objective functions, search spaces and sampler settings."""
    fn = ast.parse(source).body[0]
    objectives = [n for n in fn.body if isinstance(n, ast.FunctionDef)
                  and n.name in ("logistic_objective", "forest_objective")]
    studies = [n for n in fn.body if isinstance(n, ast.Assign)
               and ast.unparse(n.targets[0]) in ("logistic_study", "forest_study")]
    calls = [n for n in fn.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and ast.unparse(n.value.func) in ("logistic_study.optimize", "forest_study.optimize")]
    if len(objectives) != 2 or len(studies) != 2 or len(calls) != 2:
        raise ValueError("Unexpected Finch optimization structure. Review ml_experimentation.py.")
    for call in calls:
        call.value.keywords = [k for k in call.value.keywords if k.arg != "callbacks"]
    body = ast.unparse(ast.Module(body=objectives + studies + calls, type_ignores=[]))
    if any(n.id in ("emit", "log_activity", "task_id") for n in ast.walk(ast.parse(body))
           if isinstance(n, ast.Name)):
        raise ValueError("Optimization requires a backend-only helper.")
    from textwrap import indent
    return ("def optimize(X_train, y_train, cv, f1_scorer):\n"
            "    import optuna\n" + indent(body, "    ") +
            "\n    return {'logistic_regression': logistic_study.best_params,\n"
            "            'random_forest': forest_study.best_params}\n")


HEADER = '''"""Reproduce a Finch binary classification experiment.

Usage: python SCRIPT_NAME path/to/original.csv
Outputs go into a new run directory. Supply the original dataset separately.
Default training uses the recorded parameters. CV scores select the winner.
RETUNE_HELP
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    make_scorer, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,
    precision_recall_curve
)
'''

RUN = '''
def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    global ARTIFACT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Original CSV or Excel file")
    parser.add_argument("--out", type=Path, default=Path("finch_runs"))
    RETUNE_ARG
    args = parser.parse_args()
    if not args.dataset.is_file():
        parser.error("Supply a single dataset file, not a directory.")
    path = str(args.dataset)
    fingerprint = generate_dataset_fingerprint(path)
    if fingerprint["sha256"] != SHA256:
        parser.error("Dataset differs from the file used by Finch. Check the original file.")

    # 1. Inspect the original dataset and report quality and leakage findings.
    args.out.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR = Path(mkdtemp(prefix="run_", dir=args.out))
    df = load_dataset(path)
    profile = analyze_dataset(path)
    quality = assess_data_quality(df, TARGET)
    leakage = detect_data_leakage(df, TARGET)
    print("Dataset shape", df.shape, "Target", TARGET, "Positive class", POSITIVE)
    print("Quality warnings", quality["quality_warnings"])
    print("Leakage checks", leakage)
    del df

    # 2. Use the same exclusions, seed and stratified holdout as Finch.
    split = prepare_dataset(path, TARGET)
    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]
    matches = [v for v in y_train.unique() if str(v) == POSITIVE]
    if (len(matches) != 1 or y_train.nunique() != 2 or
            set(y_train.unique()) != set(y_test.unique()) or y_train.value_counts().min() < 5):
        raise ValueError("Invalid binary labels or insufficient samples for five folds.")
    positive = matches[0]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scorer = make_scorer(f1_score, pos_label=positive, zero_division=0)

    # 3. Fit preprocessing inside each CV fold. Rank by mean CV F1.
    params = PARAMETERS
    RETUNE_CALL
    models = {
MODEL_ENTRIES
    }
    scores = []
    winner = None
    best = -1
    for name, estimator in models.items():
        print("Evaluating", name, flush=True)
        pipe = build_pipeline(estimator, X_train)
        folds = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scorer,
                                n_jobs=1, error_score="raise")
        pipe.fit(X_train, y_train)
        predicted = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, list(pipe.classes_).index(positive)]
        actual, binary = (y_test == positive).astype(int), (predicted == positive).astype(int)
        mean = round(float(folds.mean()), 4)
        sd = float(folds.std())
        scores.append(dict(
            model=name, cv_f1_mean=mean, cv_f1_std=round(sd, 4),
            cv_stability="Stable" if sd <= 0.02 else "Moderately Stable" if sd <= 0.05 else "Unstable",
            cv_f1_scores=folds.round(4).tolist(),
            test_accuracy=round(float(accuracy_score(y_test, predicted)), 4),
            test_precision=round(float(precision_score(actual, binary, zero_division=0)), 4),
            test_recall=round(float(recall_score(actual, binary, zero_division=0)), 4),
            test_f1_score=round(float(f1_score(actual, binary, zero_division=0)), 4),
            test_roc_auc=round(float(roc_auc_score(actual, proba)), 4)))
        if mean > best:
            best, winner = mean, pipe

    # 4. Save the complete fitted pipeline, evaluation figures and research summary.
    scores.sort(key=lambda row: row["cv_f1_mean"], reverse=True)
    print(pd.DataFrame(scores).drop(columns="cv_f1_scores").to_string(index=False))
    plots = generate_evaluation_plots(winner, X_test, y_test, positive)
    joblib.dump(winner, ARTIFACT_DIR / "best_model.joblib", compress=3)
    summary = dict(target=TARGET, positive_label=POSITIVE, fingerprint=fingerprint,
                   data_quality=quality, leakage=leakage, parameters=params,
                   results=scores, best_model=scores[0]["model"],
                   plots={key: Path(val).name for key, val in plots.items()})
    (ARTIFACT_DIR / "results.json").write_text(
        json.dumps(summary, indent=2, default=json_default, allow_nan=False), encoding="utf-8")
    pd.DataFrame(profile["numerical_summary"]).to_csv(ARTIFACT_DIR / "numeric_summary.csv")
    print("Best model", scores[0]["model"], "Outputs", ARTIFACT_DIR.resolve())


if __name__ == "__main__":
    main()
'''

MODELS = {
    "Tuned Logistic Regression": 'LogisticRegression(**params["logistic_regression"], max_iter=2000, class_weight="balanced")',
    "Tuned Random Forest": 'RandomForestClassifier(**params["random_forest"], class_weight="balanced", random_state=42, n_jobs=-1)',
    "Extra Trees": 'ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=42)',
}


def build_script(agents, state, results, only_best=False):
    analyst = functions(agents / "data_analyst.py")
    ml = functions(agents / "ml_experimentation.py")
    plot = functions(agents / "model_evaluation.py")["generate_evaluation_plots"]
    plot = plot.replace('"Customer Churn - Confusion Matrix"', 'f"{TARGET} - Confusion Matrix"')
    name = "best_model.py" if only_best else "research_pipeline.py"
    names = [results["best_model_name"]] if only_best else list(MODELS)
    params = {key: data["best_params"] for key, data in results["optimization"].items()
              if not only_best or key in MODELS[names[0]]}
    # Round-trip through JSON before encoding Python literals. Dataset text is never code.
    config = dict(TARGET=str(state["target_column"]), POSITIVE=str(state["positive_label"]),
                  SHA256=state["dataset_fingerprint"]["sha256"], PARAMETERS=params)
    values = "\n".join(f"{k} = {ascii(v)}" for k, v in json.loads(json.dumps(config, allow_nan=False)).items())
    parts = [HEADER.replace("SCRIPT_NAME", name).replace("RETUNE_HELP",
             "" if only_best else "Use --retune to repeat both Optuna searches before evaluation."),
             values, "# Dataset inspection, quality checks and splitting"]
    parts += [analyst[k] for k in ("generate_dataset_fingerprint", "load_dataset",
              "detect_data_leakage", "assess_data_quality", "analyze_dataset", "prepare_dataset")]
    parts += ["# Preprocessing and evaluation", ml["build_pipeline"], plot]
    if not only_best:
        parts.append(tuning(ml["run_classification_experiments"]))
    parts.append(RUN.replace("RETUNE_ARG", "" if only_best else
                 'parser.add_argument("--retune", action="store_true")').replace(
                 "RETUNE_CALL", "" if only_best else
                 "if args.retune:\n        params = optimize(X_train, y_train, cv, scorer)").replace(
                 "MODEL_ENTRIES", "\n".join(f"        {k!r}: {MODELS[k]}," for k in names)))
    source = "\n\n\n".join(parts)
    compile(source, name, "exec")
    return source


def export_run(state, results):
    import joblib
    folder = OUT / str(int(state["task_id"])) / uuid4().hex
    folder.mkdir(parents=True)
    try:
        for name, single in [("research_pipeline.py", False), ("best_model.py", True)]:
            code = build_script(ROOT / "backend" / "agents", state, results, single)
            (folder / name).write_text(code, encoding="utf-8")
        dependencies = ["numpy", "pandas", "scipy", "joblib", "scikit-learn", "matplotlib", "optuna"]
        ext = Path(state["dataset_fingerprint"]["file_name"]).suffix.lower()
        dependencies += {".xlsx": ["openpyxl"], ".xls": ["xlrd"]}.get(ext, [])
        (folder / "requirements.txt").write_text(
            "".join(f"{pkg}=={version(pkg)}\n" for pkg in dependencies), encoding="utf-8")
        joblib.dump(results["best_model"], folder / "best_model.joblib", compress=3)
        return {p.name: str(p) for p in folder.iterdir()}
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def register_exports(app):
    from fastapi import Depends, HTTPException
    from fastapi.responses import FileResponse
    from sqlalchemy import text
    from backend.database import get_db

    @app.get("/research-tasks/{task_id}/exports/{filename}")
    def download_export(task_id: int, filename: str, result_id: int | None = None, db=Depends(get_db)):
        allowed = {"research_pipeline.py", "best_model.py", "best_model.joblib", "requirements.txt", "research_report.pdf"}
        if filename not in allowed:
            raise HTTPException(404, "Unknown export")
        sql = "SELECT artifact_paths FROM research_results WHERE task_id=:task"
        params = {"task": task_id}
        if result_id is not None:
            sql += " AND id=:result"
            params["result"] = result_id
        paths = db.execute(text(sql + " ORDER BY id DESC LIMIT 1"), params).scalar()
        raw = ((paths or {}).get("exports") or {}).get(filename)
        if not raw:
            raise HTTPException(404, "This run has no matching export")
        p = Path(raw).resolve()
        if p.name != filename or p.parent.parent != (OUT / str(task_id)).resolve() or not p.is_file():
            raise HTTPException(404, "Export unavailable")
        return FileResponse(p, filename=filename, media_type="application/pdf" if filename == "research_report.pdf" else "application/octet-stream")


def install():
    root = Path.cwd()
    agents = root / "backend" / "agents"
    target = root / "backend/services/code_generator.py"
    orch = agents / "orchestrator.py"
    schema = root / "backend/schemas/workflow.py"
    main = root / "backend/main.py"
    analyst = agents / "data_analyst.py"
    evaluation = agents / "model_evaluation.py"
    paths = [orch, schema, main, analyst, evaluation]
    old = {p: p.read_bytes() for p in paths}
    new = {p: data.decode("utf-8-sig").replace("\r\n", "\n") for p, data in old.items()}
    if target.exists() or "register_exports(" in new[main]:
        raise SystemExit("Existing generator or route found. No files changed.")

    def patch(file, before, after):
        if new[file].count(before) != 1:
            raise SystemExit(f"Unexpected source in {file.name}: {before!r}. No files changed.")
        new[file] = new[file].replace(before, after)

    patch(analyst, 'files = list(path.glob("*.csv"))', 'files = sorted(path.glob("*.csv"))')
    patch(evaluation, 'ax.set_title("Customer Churn - Confusion Matrix")',
          'ax.set_title(f"{y_test.name} - Confusion Matrix")')
    patch(schema, "    evaluation_paths: Optional[dict]",
          "    evaluation_paths: Optional[dict]\n    model_exports: Optional[dict]")
    patch(orch, '        evaluation_paths = generate_evaluation_plots(',
          '''        from backend.services.code_generator import export_run
        model_exports = export_run(state, results)

        evaluation_paths = generate_evaluation_plots(''')
    patch(orch, '            "experiment_results": results["results"],',
          '            "model_exports": model_exports,\n            "experiment_results": results["results"],')
    patch(orch, '        formatted_report = format_research_report(report)',
          '        paths["exports"] = state["model_exports"]\n        formatted_report = format_research_report(report)')
    new[main] += '\n\nfrom backend.services.code_generator import register_exports\nregister_exports(app)\n'
    if "persist_research_result(" not in new[main]:
        raise SystemExit("Missing persistence patch. No files changed.")
    for p, source in new.items():
        compile(source, str(p), "exec")
    for single in (True, False):
        build_script(agents, {"target_column":"Class", "positive_label":"1",
            "dataset_fingerprint":{"sha256":"0"*64}}, {"best_model_name":"Extra Trees",
            "optimization":{}}, single)
    backup = root / "artifacts" / ("before_exports_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    backup.mkdir(parents=True)
    for p, data in old.items():
        (backup / p.name).write_bytes(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copyfile(__file__, target)
        for p, source in new.items():
            p.write_text(source, encoding="utf-8")
    except Exception:
        for p, data in old.items():
            p.write_bytes(data)
        target.unlink(missing_ok=True)
        raise
    print("Installed Finch exports. Original sources saved in", backup)


if __name__ == "__main__":
    if sys.argv[1:] != ["--install"]:
        raise SystemExit("Run from the Finch folder with --install")
    install()
