"""Plotting helpers used across notebooks."""

from __future__ import annotations

from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

PathLike = str | Path


def set_plot_style() -> None:
    """Apply a consistent, presentation-ready plotting style."""
    sns.set_theme(style="whitegrid", context="talk")
    sns.set_palette(["#0b3954", "#087e8b", "#bfd7ea", "#ff5a5f", "#c81d25", "#f4d35e"])
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _subplot_grid(total_plots: int, cols: int) -> tuple[plt.Figure, np.ndarray]:
    """Create a simple subplot grid and always return a flat axes array."""
    rows = ceil(total_plots / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    return fig, np.atleast_1d(axes).ravel()


def save_figure(
    fig: plt.Figure | None = None,
    *,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    dpi: int = 300,
    bbox_inches: str = "tight",
) -> Path | None:
    """Save a figure at publication quality and create parent folders when needed."""
    if filename is None:
        return None

    figure = fig or plt.gcf()
    target_path = Path(filename) if save_dir is None else Path(save_dir) / filename
    target_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target_path, dpi=dpi, bbox_inches=bbox_inches)
    return target_path


def save_current_figure(
    *,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    dpi: int = 300,
    bbox_inches: str = "tight",
) -> Path | None:
    """Save the currently active figure using the shared project defaults."""
    return save_figure(
        plt.gcf(),
        save_dir=save_dir,
        filename=filename,
        dpi=dpi,
        bbox_inches=bbox_inches,
    )


def _finalize_figure(
    fig: plt.Figure | None = None,
    *,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Optionally save a figure, then either display it or close it quietly."""
    figure = fig or plt.gcf()
    saved_path = save_figure(figure, save_dir=save_dir, filename=filename)
    if show:
        plt.show()
    else:
        plt.close(figure)
    return saved_path


def plot_monthly_spend_distribution(
    df: pd.DataFrame,
    *,
    target_column: str = "Monthly_Spend",
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot the distribution of the spend target."""
    plt.figure(figsize=(8, 5))
    sns.histplot(df[target_column], bins=24, kde=True, color="#0b3954")
    plt.title("Distribution of Monthly Spend")
    plt.xlabel("Monthly spend")
    plt.ylabel("Customer count")
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_numeric_relationships(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    cols: int = 3,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot feature-vs-target scatter charts for several numerical fields."""
    fig, axes = _subplot_grid(len(feature_columns), cols)
    for axis, feature_name in zip(axes, feature_columns):
        sns.scatterplot(
            data=df,
            x=feature_name,
            y=target_column,
            alpha=0.35,
            s=30,
            ax=axis,
        )
        axis.set_title(f"{feature_name} vs {target_column}")
    for axis in axes[len(feature_columns) :]:
        axis.remove()
    fig.tight_layout()
    return _finalize_figure(fig, save_dir=save_dir, filename=filename, show=show)


def plot_categorical_boxplots(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    *,
    cols: int = 3,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot category-level spend distributions for several categorical fields."""
    fig, axes = _subplot_grid(len(feature_columns), cols)
    for axis, feature_name in zip(axes, feature_columns):
        sns.boxplot(data=df, x=feature_name, y=target_column, ax=axis)
        axis.set_title(f"{feature_name} vs {target_column}")
        axis.tick_params(axis="x", rotation=20)
    for axis in axes[len(feature_columns) :]:
        axis.remove()
    fig.tight_layout()
    return _finalize_figure(fig, save_dir=save_dir, filename=filename, show=show)


def plot_feature_correlation_heatmap(
    df: pd.DataFrame,
    feature_columns: list[str],
    *,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot a correlation heatmap for a selected set of columns."""
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[feature_columns].corr(), annot=True, cmap="Blues", fmt=".2f")
    plt.title("Correlation Structure")
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_single_feature_fit(
    df: pd.DataFrame,
    feature_name: str,
    target_column: str,
    artifacts: dict[str, object],
    *,
    num_points: int = 200,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Overlay the fitted single-feature regression line on the raw data."""
    x_grid = np.linspace(df[feature_name].min(), df[feature_name].max(), num_points).reshape(-1, 1)
    x_scaled = artifacts["scaler"].transform(x_grid)
    transformer = artifacts.get("transformer")
    if transformer is not None:
        x_for_model = transformer.transform(x_scaled)
    else:
        x_for_model = x_scaled

    if artifacts.get("indicator_used"):
        # Use a zero flag on the plotting grid so the fitted curve represents
        # the typical non-missing case.
        missing_flag = np.zeros((len(x_grid), 1))
        x_for_model = np.hstack([x_for_model, missing_flag])

    y_fit = artifacts["model"].predict(x_for_model)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=feature_name, y=target_column, alpha=0.3, s=30)
    plt.plot(x_grid, y_fit, color="#c81d25", linewidth=2.5)
    plt.title(f"{feature_name} vs {target_column}")
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_model_comparison(
    results_df: pd.DataFrame,
    value_column: str,
    title: str,
    *,
    label_column: str = "Model",
    ascending: bool = True,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Create a simple bar chart for comparing model metrics."""
    plt.figure(figsize=(8, 5))
    ordered = results_df.sort_values(by=value_column, ascending=ascending)
    sns.barplot(data=ordered, x=label_column, y=value_column)
    plt.xticks(rotation=30, ha="right")
    plt.title(title)
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_predicted_vs_actual(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str,
    x_label: str = "Actual",
    y_label: str = "Predicted",
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot predictions against the observed values with a 45-degree reference line."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    plt.plot(
        [np.min(y_true), np.max(y_true)],
        [np.min(y_true), np.max(y_true)],
        color="#c81d25",
        linestyle="--",
        linewidth=2,
    )
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_residuals(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str,
    x_label: str = "Predicted value",
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot residuals against predictions to check model fit patterns."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    plt.figure(figsize=(7, 4))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, color="#c81d25", linestyle="--", linewidth=2)
    plt.xlabel(x_label)
    plt.ylabel("Residual")
    plt.title(title)
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_training_history(
    history_df: pd.DataFrame,
    *,
    train_column: str = "loss",
    validation_column: str = "val_loss",
    title: str = "ANN Training History",
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot training and validation loss across epochs."""
    plt.figure(figsize=(7, 4))
    plt.plot(history_df[train_column], label="Training")
    plt.plot(history_df[validation_column], label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_confusion_matrices(
    y_true: pd.Series,
    predictions: dict[str, np.ndarray],
    *,
    display_labels: tuple[str, str] = ("Not churned", "Churned"),
    cols: int = 2,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot confusion matrices for a group of classification models."""
    fig, axes = _subplot_grid(len(predictions), cols)
    for axis, (model_name, y_pred) in zip(axes, predictions.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            display_labels=display_labels,
            ax=axis,
            colorbar=False,
        )
        axis.set_title(model_name)
    for axis in axes[len(predictions) :]:
        axis.remove()
    fig.tight_layout()
    return _finalize_figure(fig, save_dir=save_dir, filename=filename, show=show)


def plot_roc_curves(
    y_true: pd.Series,
    scores: dict[str, np.ndarray],
    *,
    title: str,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot ROC curves for a group of classification models."""
    fig, axis = plt.subplots(figsize=(8.5, 5.75))
    for model_name, y_score in scores.items():
        display = RocCurveDisplay.from_predictions(
            y_true,
            y_score,
            name=model_name,
            ax=axis,
        )
        display.line_.set_linewidth(2.2)
    axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1.25, color="#6b7280", alpha=0.8)
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_title(title)
    axis.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        title="Model",
    )
    fig.tight_layout()
    return _finalize_figure(fig, save_dir=save_dir, filename=filename, show=show)


def plot_k_selection(
    metrics_df: pd.DataFrame,
    *,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot elbow and silhouette diagnostics side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.lineplot(data=metrics_df, x="k", y="Inertia", marker="o", ax=axes[0])
    axes[0].set_title("Elbow Curve")
    sns.lineplot(data=metrics_df, x="k", y="Silhouette", marker="o", ax=axes[1])
    axes[1].set_title("Silhouette by Cluster Count")
    fig.tight_layout()
    return _finalize_figure(fig, save_dir=save_dir, filename=filename, show=show)


def plot_cluster_scatter(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    *,
    label_column: str = "Cluster",
    title: str = "Customer Clusters",
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot a two-feature cluster view using the assigned labels."""
    plt.figure(figsize=(7, 5))
    sns.scatterplot(
        data=df,
        x=x_column,
        y=y_column,
        hue=label_column,
        palette="deep",
        alpha=0.75,
    )
    plt.title(title)
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)


def plot_clusters_in_pca_space(
    projection: np.ndarray,
    labels: np.ndarray,
    *,
    title: str,
    save_dir: PathLike | None = None,
    filename: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    """Plot cluster assignments in two-dimensional PCA space."""
    plt.figure(figsize=(7, 5))
    plt.scatter(projection[:, 0], projection[:, 1], c=labels, alpha=0.75, cmap="tab10")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title(title)
    plt.tight_layout()
    return _finalize_figure(save_dir=save_dir, filename=filename, show=show)
