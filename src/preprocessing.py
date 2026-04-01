"""Preprocessing helpers shared across the project notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMNS = ("Customer_ID",)
SPEND_TARGET = "Monthly_Spend"
CHURN_TARGET = "Churned"

NUMERICAL_SPEND_FEATURES = [
    "Age",
    "Subscription_Length",
    "Support_Tickets_Raised",
    "Satisfaction_Score",
    "Discount_Offered",
    "Last_Activity",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Region",
    "Payment_Method",
]

CLASSIFICATION_NUMERICAL_FEATURES = NUMERICAL_SPEND_FEATURES + [SPEND_TARGET]

MEDIAN_IMPUTE_COLUMNS = [
    "Age",
    "Satisfaction_Score",
]

CLUSTER_FEATURES = [
    "Age",
    "Subscription_Length",
    "Support_Tickets_Raised",
    "Satisfaction_Score",
    "Discount_Offered",
    "Last_Activity",
    SPEND_TARGET,
]


def load_streaming_data(data_path: str | Path) -> pd.DataFrame:
    """Load the raw streaming dataset from a relative path."""
    return pd.read_csv(Path(data_path))


def dataset_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a compact audit view of schema quality."""
    audit_df = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null": df.notna().sum(),
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "unique_values": df.nunique(dropna=False),
        }
    )
    return audit_df.reset_index(names="column")


def summarise_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return only columns with missing values."""
    missing = pd.DataFrame(
        {
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        }
    )
    missing = missing[missing["missing"] > 0].sort_values(
        by=["missing", "missing_pct"],
        ascending=False,
    )
    return missing.reset_index(names="column")


def clean_streaming_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Apply structural cleaning while deferring statistical imputation to train-time.

    Missing values are intentionally preserved here so the modelling helpers can
    fit imputers on the training split only and avoid leakage from the test set.
    """
    cleaned = df.copy()
    cleaned = cleaned.drop(columns=list(ID_COLUMNS), errors="ignore")
    deferred_imputation_columns = [
        column for column in MEDIAN_IMPUTE_COLUMNS if column in cleaned.columns
    ]
    missing_indicator_columns = [
        f"{column}_missing"
        for column in deferred_imputation_columns
        if cleaned[column].isna().any()
    ]
    metadata = {
        "dropped_identifier_columns": list(ID_COLUMNS),
        "deferred_median_imputation_columns": deferred_imputation_columns,
        "missing_indicator_columns": missing_indicator_columns,
    }
    return cleaned, metadata


def get_spend_feature_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return the feature groups used for monthly spend prediction."""
    numerical = [column for column in NUMERICAL_SPEND_FEATURES if column in df.columns]
    categorical = [column for column in CATEGORICAL_FEATURES if column in df.columns]
    return numerical, categorical


def get_churn_feature_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return the feature groups used for churn classification."""
    numerical = [
        column for column in CLASSIFICATION_NUMERICAL_FEATURES if column in df.columns
    ]
    categorical = [column for column in CATEGORICAL_FEATURES if column in df.columns]
    return numerical, categorical


def get_cluster_features(df: pd.DataFrame) -> list[str]:
    """Return the numerical features used for customer segmentation."""
    return [column for column in CLUSTER_FEATURES if column in df.columns]


def split_feature_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split a feature frame while preserving the original column names."""
    x = df[feature_columns].copy()
    y = df[target_column].copy()
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def _get_missing_indicator_sources(
    df: pd.DataFrame,
    numerical_features: list[str],
) -> list[str]:
    """Identify which numeric fields need a companion missingness flag."""
    return [
        column
        for column in MEDIAN_IMPUTE_COLUMNS
        if column in numerical_features and column in df.columns and df[column].isna().any()
    ]


def _prepare_numeric_blocks(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    numerical_features: list[str],
    indicator_source_columns: list[str],
) -> dict[str, Any]:
    """
    Build aligned numeric matrices for models that need raw and scaled inputs.

    The same train-fitted imputer and scaler are reused across every output so
    notebooks can compare models without changing the preprocessing logic.
    """
    # Fit the imputer on the training split only to keep evaluation leakage-safe.
    imputer = SimpleImputer(strategy="median")
    x_train_num_imputed = imputer.fit_transform(x_train[numerical_features])
    x_test_num_imputed = imputer.transform(x_test[numerical_features])

    if indicator_source_columns:
        # Preserve whether a value was missing before imputation.
        x_train_missing_flags = (
            x_train[indicator_source_columns].isna().astype(int).to_numpy()
        )
        x_test_missing_flags = (
            x_test[indicator_source_columns].isna().astype(int).to_numpy()
        )
    else:
        x_train_missing_flags = np.empty((len(x_train), 0))
        x_test_missing_flags = np.empty((len(x_test), 0))

    indicator_feature_names = [
        f"{column}_missing" for column in indicator_source_columns
    ]

    scaler = StandardScaler()
    x_train_num_scaled = scaler.fit_transform(x_train_num_imputed)
    x_test_num_scaled = scaler.transform(x_test_num_imputed)

    # Some models use scaled inputs, while tree models usually work well with raw values.
    x_train_raw = np.hstack([x_train_num_imputed, x_train_missing_flags])
    x_test_raw = np.hstack([x_test_num_imputed, x_test_missing_flags])
    x_train_scaled = np.hstack([x_train_num_scaled, x_train_missing_flags])
    x_test_scaled = np.hstack([x_test_num_scaled, x_test_missing_flags])

    return {
        "x_train_num_imputed": x_train_num_imputed,
        "x_test_num_imputed": x_test_num_imputed,
        "x_train_num_scaled": x_train_num_scaled,
        "x_test_num_scaled": x_test_num_scaled,
        "x_train_missing_flags": x_train_missing_flags,
        "x_test_missing_flags": x_test_missing_flags,
        "x_train_raw": x_train_raw,
        "x_test_raw": x_test_raw,
        "x_train_scaled": x_train_scaled,
        "x_test_scaled": x_test_scaled,
        "indicator_feature_names": indicator_feature_names,
        "all_numeric_feature_names": numerical_features + indicator_feature_names,
        "imputer": imputer,
        "scaler": scaler,
    }


def prepare_numeric_feature_matrices(
    df: pd.DataFrame,
    numerical_features: list[str],
    target_column: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Split, impute, and augment numerical features with missingness flags.

    Median imputation is fit on the training split only. Binary missingness
    flags preserve whether key fields were absent in the original record.
    """
    x_train, x_test, y_train, y_test = split_feature_frame(
        df,
        numerical_features,
        target_column,
        test_size=test_size,
        random_state=random_state,
    )

    indicator_source_columns = _get_missing_indicator_sources(df, numerical_features)
    numeric_blocks = _prepare_numeric_blocks(
        x_train,
        x_test,
        numerical_features,
        indicator_source_columns,
    )

    return {
        "x_train_frame": x_train,
        "x_test_frame": x_test,
        "y_train": y_train,
        "y_test": y_test,
        **numeric_blocks,
    }


def prepare_mixed_feature_matrices(
    df: pd.DataFrame,
    numerical_features: list[str],
    categorical_features: list[str],
    target_column: str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Split, encode, and scale data for mixed-feature modelling.

    Returns both raw-combined matrices and scaled-combined matrices so notebooks
    can reuse the same preprocessing for regression, ANN, and classification.
    """
    # Split first so both numeric imputation and categorical encoding are fit on
    # the training sample only.
    x_train, x_test, y_train, y_test = split_feature_frame(
        df,
        numerical_features + categorical_features,
        target_column,
        test_size=test_size,
        random_state=random_state,
    )

    indicator_source_columns = _get_missing_indicator_sources(df, numerical_features)
    numeric_blocks = _prepare_numeric_blocks(
        x_train,
        x_test,
        numerical_features,
        indicator_source_columns,
    )

    if categorical_features:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        x_train_cat = encoder.fit_transform(x_train[categorical_features])
        x_test_cat = encoder.transform(x_test[categorical_features])
        cat_feature_names = encoder.get_feature_names_out(categorical_features).tolist()
    else:
        encoder = None
        x_train_cat = np.empty((len(x_train), 0))
        x_test_cat = np.empty((len(x_test), 0))
        cat_feature_names = []

    # Keep both raw and scaled combined matrices because different model families
    # have different preprocessing preferences.
    x_train_raw_combined = np.hstack([numeric_blocks["x_train_raw"], x_train_cat])
    x_test_raw_combined = np.hstack([numeric_blocks["x_test_raw"], x_test_cat])
    x_train_scaled_combined = np.hstack([numeric_blocks["x_train_scaled"], x_train_cat])
    x_test_scaled_combined = np.hstack([numeric_blocks["x_test_scaled"], x_test_cat])

    return {
        "x_train_frame": x_train,
        "x_test_frame": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "x_train_num": numeric_blocks["x_train_num_imputed"],
        "x_test_num": numeric_blocks["x_test_num_imputed"],
        "x_train_num_scaled": numeric_blocks["x_train_num_scaled"],
        "x_test_num_scaled": numeric_blocks["x_test_num_scaled"],
        "x_train_missing_flags": numeric_blocks["x_train_missing_flags"],
        "x_test_missing_flags": numeric_blocks["x_test_missing_flags"],
        "x_train_cat": x_train_cat,
        "x_test_cat": x_test_cat,
        "x_train_raw_numeric_with_flags": numeric_blocks["x_train_raw"],
        "x_test_raw_numeric_with_flags": numeric_blocks["x_test_raw"],
        "x_train_scaled_numeric_with_flags": numeric_blocks["x_train_scaled"],
        "x_test_scaled_numeric_with_flags": numeric_blocks["x_test_scaled"],
        "x_train_raw_combined": x_train_raw_combined,
        "x_test_raw_combined": x_test_raw_combined,
        "x_train_scaled_combined": x_train_scaled_combined,
        "x_test_scaled_combined": x_test_scaled_combined,
        "numeric_feature_names": numeric_blocks["all_numeric_feature_names"],
        "missing_indicator_feature_names": numeric_blocks["indicator_feature_names"],
        "categorical_feature_names": cat_feature_names,
        "all_scaled_feature_names": numeric_blocks["all_numeric_feature_names"] + cat_feature_names,
        "encoder": encoder,
        "imputer": numeric_blocks["imputer"],
        "scaler": numeric_blocks["scaler"],
    }


def prepare_clustering_matrix(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    """
    Impute and scale clustering features on the full analysis sample.

    Clustering is unsupervised, so there is no train/test split. Median
    imputation is still paired with missingness flags so incomplete records keep
    a trace of their original state.
    """
    # For unsupervised clustering we preprocess the full analysis sample because
    # there is no holdout target evaluation in this workflow.
    indicator_source_columns = _get_missing_indicator_sources(df, feature_columns)
    imputer = SimpleImputer(strategy="median")
    x_num_imputed = imputer.fit_transform(df[feature_columns])

    if indicator_source_columns:
        x_missing_flags = df[indicator_source_columns].isna().astype(int).to_numpy()
    else:
        x_missing_flags = np.empty((len(df), 0))

    indicator_feature_names = [
        f"{column}_missing" for column in indicator_source_columns
    ]

    scaler = StandardScaler()
    x_num_scaled = scaler.fit_transform(x_num_imputed)
    x_raw = np.hstack([x_num_imputed, x_missing_flags])
    x_scaled = np.hstack([x_num_scaled, x_missing_flags])

    return {
        "x_num_imputed": x_num_imputed,
        "x_num_scaled": x_num_scaled,
        "x_missing_flags": x_missing_flags,
        "x_raw": x_raw,
        "x_scaled": x_scaled,
        "feature_names": feature_columns + indicator_feature_names,
        "indicator_feature_names": indicator_feature_names,
        "imputer": imputer,
        "scaler": scaler,
    }
