"""Regression utilities for spend prediction and ANN benchmarking."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures, StandardScaler

from src.preprocessing import MEDIAN_IMPUTE_COLUMNS


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return consistent regression metrics for every model comparison."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_regressor(
    model: Any,
    x_train: np.ndarray | pd.DataFrame,
    x_test: np.ndarray | pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Fit a regressor and return metrics plus reusable prediction artifacts."""
    fitted_model = clone(model)
    fitted_model.fit(x_train, y_train)
    y_pred = fitted_model.predict(x_test)
    metrics = regression_metrics(y_test, y_pred)
    artifacts = {
        "model": fitted_model,
        "y_test": y_test,
        "y_pred": y_pred,
    }
    return metrics, artifacts


def evaluate_regressor_suite(
    models: dict[str, Any],
    x_train: np.ndarray | pd.DataFrame,
    x_test: np.ndarray | pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    sort_by: str = "RMSE",
    ascending: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Evaluate several regressors and return a sorted comparison table."""
    rows: list[dict[str, float | str]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for model_name, model in models.items():
        metrics, model_artifacts = evaluate_regressor(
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


def _select_regression_feature_view(
    model_name: str,
    scaled_model_names: set[str],
    x_train_scaled: np.ndarray,
    x_test_scaled: np.ndarray,
    x_train_raw: np.ndarray,
    x_test_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pick the input view that matches the model family."""
    if model_name in scaled_model_names:
        return x_train_scaled, x_test_scaled
    return x_train_raw, x_test_raw


def evaluate_regressors_with_feature_views(
    models: dict[str, Any],
    *,
    scaled_model_names: set[str],
    x_train_scaled: np.ndarray,
    x_test_scaled: np.ndarray,
    x_train_raw: np.ndarray,
    x_test_raw: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    sort_by: str = "RMSE",
    ascending: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """
    Evaluate models that need different input views.

    Linear-style models usually work best on scaled features, while tree-based
    models can use the raw feature block directly. This helper keeps that logic
    in one place so the notebooks stay shorter and easier to follow.
    """
    rows: list[dict[str, float | str]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    for model_name, model in models.items():
        x_train, x_test = _select_regression_feature_view(
            model_name,
            scaled_model_names,
            x_train_scaled,
            x_test_scaled,
            x_train_raw,
            x_test_raw,
        )

        metrics, model_artifacts = evaluate_regressor(
            model,
            x_train,
            x_test,
            y_train,
            y_test,
        )
        rows.append({"Model": model_name, **metrics})
        artifacts[model_name] = model_artifacts

    combined_results = (
        pd.DataFrame(rows)
        .sort_values(by=sort_by, ascending=ascending)
        .reset_index(drop=True)
    )
    return combined_results, artifacts


def run_single_feature_baselines(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    poly_degree: int = 2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, dict[str, Any]]]]:
    """
    Train linear and polynomial baselines for each standalone feature.

    The returned artifacts make it easy for notebooks to reproduce fit lines,
    predictions, and diagnostic plots without duplicating code.
    """
    rows: list[dict[str, float | str]] = []
    artifacts: dict[str, dict[str, dict[str, Any]]] = {}
    target = df[target_column]

    for feature_name in feature_columns:
        x = df[[feature_name]].copy()
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            target,
            test_size=test_size,
            random_state=random_state,
        )

        indicator_used = (
            feature_name in MEDIAN_IMPUTE_COLUMNS and df[feature_name].isna().any()
        )
        # Even in the one-feature case, keep the preprocessing consistent with
        # the main supervised workflow.
        imputer = SimpleImputer(strategy="median")
        x_train_imputed = imputer.fit_transform(x_train)
        x_test_imputed = imputer.transform(x_test)

        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train_imputed)
        x_test_scaled = scaler.transform(x_test_imputed)

        if indicator_used:
            # Add a simple flag so the model can still see whether the original
            # value was missing before we filled it.
            x_train_indicator = x_train[feature_name].isna().astype(int).to_numpy().reshape(-1, 1)
            x_test_indicator = x_test[feature_name].isna().astype(int).to_numpy().reshape(-1, 1)
            x_train_linear = np.hstack([x_train_scaled, x_train_indicator])
            x_test_linear = np.hstack([x_test_scaled, x_test_indicator])
        else:
            x_train_linear = x_train_scaled
            x_test_linear = x_test_scaled

        linear_model = LinearRegression()
        linear_model.fit(x_train_linear, y_train)
        linear_pred = linear_model.predict(x_test_linear)
        linear_metrics = regression_metrics(y_test, linear_pred)

        transformer = PolynomialFeatures(degree=poly_degree, include_bias=False)
        x_train_poly = transformer.fit_transform(x_train_scaled)
        x_test_poly = transformer.transform(x_test_scaled)

        if indicator_used:
            x_train_poly = np.hstack([x_train_poly, x_train_indicator])
            x_test_poly = np.hstack([x_test_poly, x_test_indicator])

        poly_model = LinearRegression()
        poly_model.fit(x_train_poly, y_train)
        poly_pred = poly_model.predict(x_test_poly)
        poly_metrics = regression_metrics(y_test, poly_pred)

        best_model_name = (
            "Polynomial Regression"
            if poly_metrics["R2"] > linear_metrics["R2"]
            else "Linear Regression"
        )
        best_r2 = max(linear_metrics["R2"], poly_metrics["R2"])

        rows.append(
            {
                "Feature": feature_name,
                "Linear_R2": linear_metrics["R2"],
                "Linear_RMSE": linear_metrics["RMSE"],
                "Linear_MAE": linear_metrics["MAE"],
                "Poly_R2": poly_metrics["R2"],
                "Poly_RMSE": poly_metrics["RMSE"],
                "Poly_MAE": poly_metrics["MAE"],
                "Best_Model": best_model_name,
                "Best_R2": best_r2,
            }
        )

        artifacts[feature_name] = {
            "linear": {
                "model": linear_model,
                "scaler": scaler,
                "imputer": imputer,
                "transformer": None,
                "indicator_used": indicator_used,
                "y_test": y_test,
                "y_pred": linear_pred,
                "metrics": linear_metrics,
            },
            "polynomial": {
                "model": poly_model,
                "scaler": scaler,
                "imputer": imputer,
                "transformer": transformer,
                "indicator_used": indicator_used,
                "y_test": y_test,
                "y_pred": poly_pred,
                "metrics": poly_metrics,
            },
        }

    results_df = pd.DataFrame(rows).sort_values(
        by=["Best_R2", "Poly_R2", "Linear_R2"],
        ascending=False,
    )
    return results_df.reset_index(drop=True), artifacts


def get_numeric_regression_models(random_state: int = 42) -> dict[str, Any]:
    """Return the numerical-only regression models used in the comparison."""
    return {
        "LassoRegression_1": Lasso(alpha=0.5),
        "RidgeRegression_1": Ridge(alpha=1.0),
        "LinearRegression_1": LinearRegression(),
        "RandomForestRegressor_1": RandomForestRegressor(
            random_state=random_state,
            n_jobs=1,
        ),
    }


def get_mixed_feature_regression_models(random_state: int = 42) -> dict[str, Any]:
    """Return the mixed-feature regression models used in the comparison."""
    return {
        "RidgeRegression_2": Ridge(alpha=1.0),
        "LinearRegression_2": LinearRegression(),
        "LassoRegression_2": Lasso(alpha=0.5),
        "RandomForestRegressor_2": RandomForestRegressor(
            random_state=random_state,
            n_jobs=1,
        ),
    }


def coefficient_table(
    model: Any,
    feature_names: list[str] | np.ndarray,
    *,
    sort_by_magnitude: bool = True,
) -> pd.DataFrame:
    """Create a readable coefficient table for linear-style models."""
    if not hasattr(model, "coef_"):
        raise ValueError("The supplied model does not expose coefficients.")

    coefficient_df = pd.DataFrame(
        {
            "Feature": list(feature_names),
            "Coefficient": np.ravel(model.coef_),
        }
    )

    if sort_by_magnitude:
        coefficient_df["AbsCoefficient"] = coefficient_df["Coefficient"].abs()
        coefficient_df = coefficient_df.sort_values(
            by="AbsCoefficient",
            ascending=False,
        )

    return coefficient_df.reset_index(drop=True)


def build_ann_regressor(input_dim: int):
    """Create the ANN architecture used in the source notebook."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Input

    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(64, activation="relu"),
            Dropout(0.2),
            Dense(64, activation="relu"),
            Dense(1, activation="linear"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mean_squared_error"],
    )
    return model


def train_ann_regressor(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    *,
    validation_split: float = 0.1,
    epochs: int = 200,
    patience: int = 20,
    verbose: int = 0,
    random_state: int = 42,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    Scale inputs with MinMax scaling, train the ANN, and return diagnostics.
    """
    import logging
    import os
    import warnings

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="tensorflow")
    warnings.filterwarnings("ignore", category=UserWarning, module="keras")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="keras")
    warnings.filterwarnings(
        "ignore",
        message=".*sparse_softmax_cross_entropy is deprecated.*",
    )

    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    # TensorFlow can be noisy in notebooks, so keep the training output focused
    # on the metrics we actually want to show.
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    logging.getLogger("absl").setLevel(logging.ERROR)
    tf.get_logger().setLevel("ERROR")
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
    tf.keras.utils.set_random_seed(random_state)

    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = build_ann_regressor(x_train_scaled.shape[1])
    # Early stopping keeps the benchmark practical and avoids unnecessary epochs.
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    history = model.fit(
        x_train_scaled,
        y_train,
        validation_split=validation_split,
        epochs=epochs,
        callbacks=[early_stopping],
        verbose=verbose,
    )

    y_pred = model.predict(x_test_scaled, verbose=0).ravel()
    metrics = regression_metrics(y_test, y_pred)

    artifacts = {
        "model": model,
        "scaler": scaler,
        "y_test": y_test,
        "y_pred": y_pred,
        "history_df": pd.DataFrame(history.history),
        "history": history,
    }
    return metrics, artifacts
