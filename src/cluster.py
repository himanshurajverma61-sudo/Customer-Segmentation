"""KMeans clustering with silhouette evaluation across K=2..6 (NumPy backend)."""

import numpy as np
import pandas as pd

from . import config
from .ml_numpy import kmeans, silhouette_score, fit_predict


def kmeans_scores(X: pd.DataFrame, k_range=None) -> pd.DataFrame:
    """Silhouette scores for KMeans over k in k_range (default 2..6)."""
    k_range = range(config.K_MIN, config.K_MAX + 1) if k_range is None else k_range
    rows = []
    for k in k_range:
        centers, labels, inert = kmeans(
            X.values, k, seed=config.RANDOM_STATE, n_init=config.N_INIT
        )
        sil = silhouette_score(X.values, labels) if len(set(labels)) > 1 else float("nan")
        rows.append({"k": k, "silhouette": sil, "inertia": inert})
        print(f"K={k}: silhouette={sil:.4f} inertia={inert:.1f}")
    scores = pd.DataFrame(rows)
    return scores


def pick_best_k(scores: pd.DataFrame) -> int:
    """Pick k with the highest silhouette score.

    Handles the case where all scores are missing: falls back to K_MIN.
    """
    valid = scores.dropna(subset=["silhouette"])
    if len(valid) == 0:
        return int(scores["k"].iloc[0])
    best = valid.sort_values("silhouette", ascending=False).iloc[0]
    return int(best["k"])


def fit_kmeans(X: pd.DataFrame, k: int) -> tuple:
    """Fit KMeans with k clusters; return (model, labels Series)."""
    labels = fit_predict(X.values, k, seed=config.RANDOM_STATE, n_init=config.N_INIT)
    labels = pd.Series(labels, index=X.index, name="cluster")
    return None, labels


def name_clusters(rfm_orig: pd.DataFrame, labels: pd.Series, k: int) -> dict:
    """Label each cluster by its dominant RFM direction on original (unlogged) values."""
    orig = rfm_orig[["recency_days", "frequency", "monetary"]].copy()
    orig["cluster"] = labels.values
    log = np.log(orig[["recency_days", "frequency", "monetary"]].clip(lower=1e-9))
    log["cluster"] = labels.values

    med = log.groupby("cluster")[["recency_days", "frequency", "monetary"]].median()
    overall = log[["recency_days", "frequency", "monetary"]].median()

    names = {}
    for c in range(k):
        if c not in med.index:
            names[int(c)] = "Other"
            continue
        row = med.loc[c]
        parts = []
        if row["recency_days"] > overall["recency_days"]:
            parts.append("dormant")
        else:
            parts.append("active")
        if row["frequency"] > overall["frequency"] and row["monetary"] > overall["monetary"]:
            parts.append("high-value")
        elif row["frequency"] < overall["frequency"] and row["monetary"] < overall["monetary"]:
            parts.append("low-value")
        else:
            parts.append("mid-value")
        names[int(c)] = ", ".join(parts)
    return names


def segment_report(rfm_orig: pd.DataFrame, labels: pd.Series, names: dict) -> pd.DataFrame:
    """Cluster summary table: n customers, share, revenue share, median R/F/M per cluster."""
    orig = rfm_orig[["recency_days", "frequency", "monetary"]].copy()
    orig["cluster"] = labels.values
    rows = []
    total = len(orig)
    total_revenue = float(orig["monetary"].sum())
    for c in sorted(orig["cluster"].unique()):
        sub = orig[orig["cluster"] == c]
        sub_revenue = float(sub["monetary"].sum())
        rows.append(
            {
                "cluster": int(c),
                "name": names.get(int(c), "Other"),
                "n_customers": len(sub),
                "share_pct": round(100 * len(sub) / total, 1),
                "total_revenue": round(sub_revenue, 2),
                "revenue_share_pct": round(100 * sub_revenue / total_revenue, 1) if total_revenue else 0.0,
                "median_recency_days": round(float(sub["recency_days"].median()), 1),
                "median_frequency": round(float(sub["frequency"].median()), 2),
                "median_monetary": round(float(sub["monetary"].median()), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("cluster")