"""Pure-NumPy implementations of StandardScaler, KMeans, silhouette score and PCA.

scikit-learn's compiled extensions are blocked by Windows Application Control,
so the ML math is implemented here with NumPy only (numpy loads fine).
The API mirrors sklearn so the pipeline call sites stay unchanged.
"""

import numpy as np


class StandardScaler:
    """StandardScaler: fit computes mean/std; transform standardizes columns."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class PCA:
    """PCA via SVD; n_components components; explained_variance_ratio_ kept."""

    def __init__(self, n_components=None, random_state=None):
        self.n_components = n_components
        self.random_state = random_state
        self.components_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # SVD
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        var = (S ** 2) / max(1, Xc.shape[0] - 1)
        total = var.sum()
        ratio = var / total if total > 0 else var * 0
        k = self.n_components if self.n_components is not None else X.shape[1]
        self.components_ = Vt[:k]
        self.explained_variance_ratio_ = ratio[:k]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def _init_centroids(X, k, seed):
    """KMeans++ initialization with a fixed seed."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((X[:, None, :] - np.array(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        probs = d2 / d2.sum() if d2.sum() > 0 else np.ones(n) / n
        idx = rng.choice(n, p=probs)
        centers.append(X[idx])
    return np.array(centers)


def kmeans(X, k, seed=42, n_init=10, max_iter=300, tol=1e-4):
    """KMeans; returns (centroids, labels, inertia).

    n_init restarts with different seeds (kmeans++ each run); keeps best inertia.
    Deterministic given seed.
    """
    X = np.asarray(X, dtype=float)
    best = None
    for run in range(n_init):
        rng = np.random.default_rng(seed + run)
        centers = _init_centroids(X, k, seed + run)
        labels = np.zeros(X.shape[0], dtype=int)
        for _ in range(max_iter):
            d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            new_labels = d2.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            for j in range(k):
                pts = X[labels == j]
                if len(pts):
                    centers[j] = pts.mean(axis=0)
                else:
                    centers[j] = X[rng.integers(X.shape[0])]
        d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(axis=1)
        inertia = float(np.min(d2, axis=1).sum())
        if best is None or inertia < best[2]:
            best = (centers.copy(), labels.copy(), inertia)
    return best


def fit_predict(X, k, seed=42, n_init=10):
    centers, labels, inertia = kmeans(X, k, seed=seed, n_init=n_init)
    return labels


def silhouette_score(X, labels):
    """Mean silhouette coefficient over all samples (Euclidean).

    Singleton clusters receive a silhouette of 0 (no intra-cluster neighbours).
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    n = X.shape[0]
    uniq = np.unique(labels)
    if n < 2:
        return float("nan")
    if len(uniq) < 2:
        return float("nan")
    # Pairwise Euclidean distances; diagonal = inf (exclude self).
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    d = np.sqrt(d2)
    np.fill_diagonal(d, np.inf)
    s_all = []
    for c in uniq:
        idx = np.where(labels == c)[0]
        for i in idx:
            same = d[i][idx]
            same = same[same != np.inf]
            if len(same) == 0:
                # singleton cluster -> silhouette 0
                s_all.append(0.0)
                continue
            a = same.mean() if len(same) else 0.0
            b = np.inf
            for other in uniq:
                if other == c:
                    continue
                odx = np.where(labels == other)[0]
                b = min(b, d[i][odx].mean())
            max_ab = max(a, b)
            s = (b - a) / max_ab if max_ab > 0 else 0.0
            s_all.append(s)
    return float(np.mean(s_all)) if s_all else float("nan")
