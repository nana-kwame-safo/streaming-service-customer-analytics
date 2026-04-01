"""Classification helpers for the churn modelling workflow."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.svm import SVC


def classification_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """Return the core binary-classification metrics used in the notebooks."""
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC_ROC": float(roc_auc_score(y_true, y_score)),
    }


def evaluate_classifier(
    model: Any,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fit one classifier and return both metrics and prediction artifacts."""
    fitted_model = clone(model)
    fitted_model.fit(x_train, y_train)
    y_pred = fitted_model.predict(x_test)

    # Use probabilities when available, otherwise fall back to the decision score
    # so AUC can still be calculated.
    if hasattr(fitted_model, "predict_proba"):
        y_score = fitted_model.predict_proba(x_test)[:, 1]
    else:
        y_score = fitted_model.decision_function(x_test)

    metrics = classification_metrics(y_test, y_pred, y_score)
    artifacts = {
        "model": fitted_model,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_score": y_score,
    }
    return metrics, artifacts


def evaluate_classifier_suite(
    models: dict[str, Any],
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    sort_by: str = "F1",
    ascending: bool = False,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate several classifiers and return a sorted results table."""
    rows: list[dict[str, float | str]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for model_name, model in models.items():
        metrics, model_artifacts = evaluate_classifier(
            model,
            x_train,
            x_test,
            y_train,
            y_test,
        )
        rows.append({"Model": model_name, **metrics})
        artifacts[model_name] = model_artifacts

    results_df = (
        pd.DataFrame(rows)
        .sort_values(by=sort_by, ascending=ascending)
        .reset_index(drop=True)
    )
    return results_df, artifacts


def get_churn_models(random_state: int = 42) -> dict[str, Any]:
    """Return the churn models compared in the notebooks."""
    return {
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1,
        ),
        "SVM_RBF": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        ),
    }
