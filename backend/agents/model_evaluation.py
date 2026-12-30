from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve
)


ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def generate_evaluation_plots(
    model,
    X_test,
    y_test,
    positive_label
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    paths = {}

    # Resolve string labels to their actual dataset type.
    matching_labels = [
        label for label in model.classes_
        if str(label) == str(positive_label)
    ]

    if not matching_labels:
        raise ValueError(
            f"Positive label '{positive_label}' not found in model classes."
        )

    positive_label = matching_labels[0]

    actual = (y_test == positive_label).astype(int)

    positive_index = list(model.classes_).index(positive_label)
    probabilities = model.predict_proba(X_test)[:, positive_index]

    predictions = model.predict(X_test)
    predicted = (predictions == positive_label).astype(int)

    # 1. Confusion Matrix
    matrix = confusion_matrix(actual, predicted, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))

    negative_label = next(
        label for label in model.classes_
        if label != positive_label
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=[
            str(negative_label),
            str(positive_label)
        ]
    )

    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{y_test.name} - Confusion Matrix")

    path = ARTIFACT_DIR / f"confusion_matrix_{timestamp}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    paths["confusion_matrix"] = str(path.resolve())

    # 2. ROC Curve
    false_positive_rate, true_positive_rate, _ = roc_curve(
        actual, probabilities
    )

    roc_auc = auc(false_positive_rate, true_positive_rate)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"ROC-AUC = {roc_auc:.4f}"
    )

    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic")
    ax.legend()
    ax.grid(alpha=0.3)

    path = ARTIFACT_DIR / f"roc_curve_{timestamp}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    paths["roc_curve"] = str(path.resolve())

    # 3. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(
        actual, probabilities
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.grid(alpha=0.3)

    path = ARTIFACT_DIR / f"precision_recall_{timestamp}.png"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)

    paths["precision_recall_curve"] = str(path.resolve())

    # 4. Feature Importance
    fitted_model = model.named_steps["model"]
    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(fitted_model, "feature_importances_"):
        importance = fitted_model.feature_importances_

    elif hasattr(fitted_model, "coef_"):
        importance = np.abs(fitted_model.coef_[0])

    else:
        importance = None

    if importance is not None:
        top_indices = np.argsort(importance)[-15:]

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            feature_names[top_indices],
            importance[top_indices]
        )

        ax.set_xlabel("Importance")
        ax.set_title("Top 15 Feature Importances")
        ax.grid(axis="x", alpha=0.3)

        path = ARTIFACT_DIR / f"feature_importance_{timestamp}.png"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)

        paths["feature_importance"] = str(path.resolve())

    return paths
