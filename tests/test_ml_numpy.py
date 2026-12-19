"""Unit tests for the pure-NumPy ML implementation (ml_numpy.py)."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ml_numpy import StandardScaler, PCA, kmeans, silhouette_score, fit_predict


def test_standard_scaler_standardizes():
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    assert np.allclose(Xs.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Xs.std(axis=0), 1, atol=1e-9)


def test_standard_scaler_constant_column():
    X = np.array([[5.0, 2.0], [5.0, 4.0], [5.0, 6.0]])
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    assert np.allclose(Xs[:, 0], 0, atol=1e-9)  # zero-variance column -> zeros


def test_silhouette_singleton_cluster_is_zero():
    # NaN when there is fewer than 2 distinct clusters
    assert np.isnan(silhouette_score(np.array([[0.0, 0.0]]), np.array([0])))
    assert np.isnan(silhouette_score(np.array([[0.0, 0.0], [1.0, 1.0]]),
                                       np.array([0, 0])))
    # Singleton cluster (point far away) + tight cluster:
    # singleton s == 0; each tight-cluster point: a == 0, b == 10 => s == 1.0
    X = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 0.0], [10.0, 0.0]])
    labels = np.array([0, 1, 1, 1])
    s = silhouette_score(X, labels)
    assert np.isclose(s, 0.75)  # (0 + 1 + 1 + 1) / 4


def test_silhouette_well_separated_clusters_near_one():
    X = np.array([[0.0, 0.0], [0.1, 0.1], [0.0, 0.1],
                  [5.0, 5.0], [5.1, 5.0], [5.0, 5.1]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    s = silhouette_score(X, labels)
    assert s > 0.9


def test_kmeans_recovers_two_clusters():
    rng = np.random.default_rng(0)
    a = rng.normal([0, 0], 0.1, (50, 2))
    b = rng.normal([5, 5], 0.1, (50, 2))
    X = np.vstack([a, b])
    centers, labels, inertia = kmeans(X, k=2, seed=42)
    assert len(np.unique(labels)) == 2
    assert labels[:50].sum() == 0 or labels[:50].sum() == 50


def test_pca_shape_and_explained_variance():
    X = np.random.default_rng(1).normal(size=(100, 5))
    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)
    assert Z.shape == (100, 2)
    evr = pca.explained_variance_ratio_
    assert evr.shape == (2,)
    assert np.all(np.isfinite(evr)) and np.all(evr >= 0)
    assert abs(evr.sum() - 1.0) < 1e-6 or evr.sum() <= 1.0 + 1e-6


def test_fit_predict_labels():
    X = np.array([[0.0], [1.0], [10.0], [11.0]])
    labels = fit_predict(X, k=2, seed=42)
    assert len(np.unique(labels)) == 2
