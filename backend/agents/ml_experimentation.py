from backend.activity import log_activity
import numpy as np
import optuna

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    make_scorer
)


optuna.logging.set_verbosity(optuna.logging.WARNING)


def build_pipeline(model, X):
    numerical_columns = X.select_dtypes(include=np.number).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def run_classification_experiments(
    prepared_data: dict,
    positive_label="Yes",
    task_id: int | None = None
) -> dict:

    def emit(action, message, status="running", details=None):
        if task_id is not None:
            log_activity(
                task_id,
                "ml_experimentation",
                action,
                message,
                status,
                details
            )

    def trial_callback(model_name, total=20):

        def callback(study, trial):

            completed = trial.state == optuna.trial.TrialState.COMPLETE

            best_score = None

            if any(
                t.state == optuna.trial.TrialState.COMPLETE
                for t in study.trials
            ):
                best_score = round(float(study.best_value), 4)

            emit(
                "optimization_trial",
                f"{model_name}: Trial {trial.number + 1}/{total} "
                f"({trial.state.name.lower()})",
                "completed" if completed else "warning",
                {
                    "model": model_name,
                    "trial": trial.number + 1,
                    "total_trials": total,
                    "trial_state": trial.state.name,
                    "cv_f1": (
                        round(float(trial.value), 4)
                        if completed else None
                    ),
                    "best_cv_f1": best_score,
                    "parameters": trial.params
                }
            )

        return callback

    X_train = prepared_data["X_train"]
    X_test = prepared_data["X_test"]
    y_train = prepared_data["y_train"]
    y_test = prepared_data["y_test"]

    # Validate feature and target alignment before optimization.
    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target have inconsistent sample counts."
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            "Testing features and target have inconsistent sample counts."
        )

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training and testing datasets cannot be empty.")

    if y_train.nunique() != 2:
        raise ValueError("Currently, only binary classification is supported.")

    matching_labels = [
        label for label in y_train.unique()
        if str(label) == str(positive_label)
    ]

    if not matching_labels:
        raise ValueError(f"Positive label '{positive_label}' not found.")

    positive_label = matching_labels[0]

    if y_test.nunique() != 2:
        raise ValueError(
            "Test data must contain both classes for binary evaluation."
        )

    if positive_label not in y_test.unique():
        raise ValueError(
            f"Positive label '{positive_label}' not found in test data."
        )

    if y_train.value_counts().min() < 5:
        raise ValueError("Each class needs at least 5 samples for 5-fold CV.")

    emit(
        "training_data_validated",
        f"Validated {len(X_train)} training and {len(X_test)} testing samples",
        "completed",
        {
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "features": X_train.shape[1],
            "cv_folds": 5
        }
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    f1_scorer = make_scorer(
        f1_score,
        pos_label=positive_label,
        zero_division=0
    )

    # Optimize Logistic Regression.
    def logistic_objective(trial):
        model = LogisticRegression(
            C=trial.suggest_float("C", 0.001, 100, log=True),
            max_iter=2000,
            class_weight="balanced",
            solver="lbfgs"
        )

        pipeline = build_pipeline(model, X_train)

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=f1_scorer,
            n_jobs=-1
        )

        return float(np.mean(scores))

    # Optimize Random Forest.
    def forest_objective(trial):
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 100, 400, step=100),
            max_depth=trial.suggest_int("max_depth", 3, 25),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        pipeline = build_pipeline(model, X_train)

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=f1_scorer,
            n_jobs=1
        )

        return float(np.mean(scores))

    logistic_study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    emit(
        "optimization_started",
        "Optimizing Logistic Regression using Optuna",
        details={"model": "Logistic Regression", "total_trials": 20}
    )

    logistic_study.optimize(
        logistic_objective,
        n_trials=20,
        callbacks=[trial_callback("Logistic Regression")]
    )

    emit(
        "optimization_completed",
        "Logistic Regression optimization completed",
        "completed",
        {
            "model": "Logistic Regression",
            "best_cv_f1": round(float(logistic_study.best_value), 4),
            "best_params": logistic_study.best_params,
            "trials": len(logistic_study.trials)
        }
    )

    forest_study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42)
    )

    emit(
        "optimization_started",
        "Optimizing Random Forest using Optuna",
        details={"model": "Random Forest", "total_trials": 20}
    )

    forest_study.optimize(
        forest_objective,
        n_trials=20,
        callbacks=[trial_callback("Random Forest")]
    )

    emit(
        "optimization_completed",
        "Random Forest optimization completed",
        "completed",
        {
            "model": "Random Forest",
            "best_cv_f1": round(float(forest_study.best_value), 4),
            "best_params": forest_study.best_params,
            "trials": len(forest_study.trials)
        }
    )

    models = {
        "Tuned Logistic Regression": LogisticRegression(
            C=logistic_study.best_params["C"],
            max_iter=2000,
            class_weight="balanced"
        ),
        "Tuned Random Forest": RandomForestClassifier(
            **forest_study.best_params,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42
        )
    }

    results = []
    trained_models = {}

    for name, model in models.items():

        emit(
            "cross_validation_started",
            f"Running 5-fold cross-validation for {name}",
            details={"model": name, "folds": 5}
        )

        pipeline = build_pipeline(model, X_train)

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=f1_scorer,
            n_jobs=-1
        )

        emit(
            "cross_validation_completed",
            f"{name} cross-validation completed",
            "completed",
            {
                "model": name,
                "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
                "cv_f1_std": round(float(np.std(cv_scores)), 4),
                "fold_scores": [float(s) for s in cv_scores]
            }
        )

        emit(
            "model_training",
            f"Training {name} on the full training set",
            details={"model": name}
        )

        pipeline.fit(X_train, y_train)

        emit(
            "model_evaluation",
            f"Evaluating {name} on the test set",
            details={"model": name}
        )

        predictions = pipeline.predict(X_test)

        positive_index = list(pipeline.classes_).index(positive_label)
        probabilities = pipeline.predict_proba(X_test)[:, positive_index]

        actual_binary = (y_test == positive_label).astype(int)
        predicted_binary = (predictions == positive_label).astype(int)

        cv_mean = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))

        if cv_std <= 0.02:
            stability = "Stable"
        elif cv_std <= 0.05:
            stability = "Moderately Stable"
        else:
            stability = "Unstable"

        metrics = {
            "model": name,
            "cv_f1_mean": round(cv_mean, 4),
            "cv_f1_std": round(cv_std, 4),
            "cv_stability": stability,
            "cv_f1_scores": [
                round(float(score), 4) for score in cv_scores
            ],
            "test_accuracy": round(
                accuracy_score(y_test, predictions), 4
            ),
            "test_precision": round(
                precision_score(
                    actual_binary, predicted_binary, zero_division=0
                ), 4
            ),
            "test_recall": round(
                recall_score(
                    actual_binary, predicted_binary, zero_division=0
                ), 4
            ),
            "test_f1_score": round(
                f1_score(
                    actual_binary, predicted_binary, zero_division=0
                ), 4
            ),
            "test_roc_auc": round(
                roc_auc_score(actual_binary, probabilities), 4
            )
        }

        emit(
            "model_evaluated",
            f"{name} evaluation completed",
            "completed",
            metrics
        )

        results.append(metrics)
        trained_models[name] = pipeline

    results.sort(
        key=lambda result: result["cv_f1_mean"],
        reverse=True
    )

    best_model_name = results[0]["model"]

    emit(
        "best_model_selected",
        f"Selected {best_model_name} using cross-validation F1",
        "completed",
        {
            "model": best_model_name,
            "selection_metric": "cv_f1_mean",
            "metrics": results[0],
            "models_compared": len(results)
        }
    )

    return {
        "results": results,
        "best_model_name": best_model_name,
        "best_metrics": results[0],
        "best_model": trained_models[best_model_name],
        "optimization": {
            "logistic_regression": {
                "best_params": logistic_study.best_params,
                "best_cv_f1": round(logistic_study.best_value, 4),
                "trials": len(logistic_study.trials)
            },
            "random_forest": {
                "best_params": forest_study.best_params,
                "best_cv_f1": round(forest_study.best_value, 4),
                "trials": len(forest_study.trials)
            }
        },
        "reproducibility": {
            "random_seed": 42,
            "cv_folds": 5,
            "cv_strategy": "StratifiedKFold",
            "optuna_trials_per_model": 20,
            "optimization_sampler": "TPESampler"
        }
    }
