"""Clustering helpers for customer segmentation analysis."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_kmeans_range(
    x_scaled: np.ndarray,
    k_values: Iterable[int],
    *,
    random_state: int = 42,
    n_init: int = 10,
) -> pd.DataFrame:
    """Score a range of k values for k-Means model selection."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init)
        labels = model.fit_predict(x_scaled)
        rows.append(
            {
                "k": k,
                "Inertia": float(model.inertia_),
                "Silhouette": float(silhouette_score(x_scaled, labels)),
                "Davies_Bouldin": float(davies_bouldin_score(x_scaled, labels)),
                "Calinski_Harabasz": float(calinski_harabasz_score(x_scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def fit_kmeans(
    x_scaled: np.ndarray,
    n_clusters: int,
    *,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[KMeans, np.ndarray]:
    """Fit a k-Means model and return both the estimator and labels."""
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init)
    labels = model.fit_predict(x_scaled)
    return model, labels


def fit_agglomerative(
    x_scaled: np.ndarray,
    n_clusters: int,
) -> tuple[AgglomerativeClustering, np.ndarray]:
    """Fit Ward-linkage agglomerative clustering."""
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    labels = model.fit_predict(x_scaled)
    return model, labels


def search_best_dbscan(
    x_scaled: np.ndarray,
    eps_values: Iterable[float],
    min_samples_values: Iterable[int],
) -> tuple[dict[str, float | int] | None, np.ndarray | None]:
    """Run a small DBSCAN grid search and keep the best silhouette score."""
    best_config: dict[str, float | int] | None = None
    best_labels: np.ndarray | None = None
    best_silhouette = -1.0

    for eps in eps_values:
        for min_samples in min_samples_values:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(x_scaled)

            # Skip settings that collapse into one cluster or pure noise because
            # silhouette is not meaningful in that case.
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            if n_clusters < 2:
                continue

            silhouette = silhouette_score(x_scaled, labels)
            if silhouette > best_silhouette:
                best_silhouette = silhouette
                best_config = {
                    "eps": float(eps),
                    "min_samples": int(min_samples),
                    "clusters": int(n_clusters),
                    "noise_ratio": float((labels == -1).mean()),
                }
                best_labels = labels

    return best_config, best_labels


def clustering_report(x_scaled: np.ndarray, labels: np.ndarray, name: str) -> dict[str, float | int | str]:
    """Summarise one clustering solution with comparable quality metrics."""
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    noise_ratio = float((labels == -1).mean()) if -1 in set(labels) else 0.0

    if n_clusters < 2:
        return {
            "Algorithm": name,
            "Clusters": int(n_clusters),
            "Noise_Ratio": noise_ratio,
            "Silhouette": np.nan,
            "Calinski_Harabasz": np.nan,
        }

    return {
        "Algorithm": name,
        "Clusters": int(n_clusters),
        "Noise_Ratio": noise_ratio,
        "Silhouette": float(silhouette_score(x_scaled, labels)),
        "Calinski_Harabasz": float(calinski_harabasz_score(x_scaled, labels)),
    }


def compare_clustering_algorithms(
    x_scaled: np.ndarray,
    label_map: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build one comparison table across several clustering algorithms."""
    rows = [clustering_report(x_scaled, labels, name) for name, labels in label_map.items()]
    return pd.DataFrame(rows).sort_values(by="Silhouette", ascending=False).reset_index(drop=True)


def compute_cluster_profiles(
    df: pd.DataFrame,
    labels: np.ndarray,
    feature_columns: list[str],
    *,
    label_column: str = "Cluster",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Attach labels to the dataset and calculate simple cluster summaries."""
    annotated = df.copy()
    annotated[label_column] = labels
    summary = annotated.groupby(label_column)[feature_columns].mean(numeric_only=True)
    separating_features = summary.var().sort_values(ascending=False)
    separating_features.name = "Between_Cluster_Variance"
    return annotated, summary, separating_features


def project_with_pca(
    x_scaled: np.ndarray,
    *,
    n_components: int = 2,
) -> tuple[np.ndarray, PCA]:
    """Project the clustering feature space into two PCA dimensions for plotting."""
    model = PCA(n_components=n_components)
    projection = model.fit_transform(x_scaled)
    return projection, model
