"""End-to-end pipeline: load -> clean -> RFM -> log/scale -> KMeans(2..6) -> outputs.

Usage:
    python scripts/run_analysis.py            # full pipeline
    python scripts/run_analysis.py --k 4     # force k=4 (no grid search)
"""

import argparse
import sys
from pathlib import Path

# Allow running from repo root regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src import config, data, features, cluster, report, visualize


def run_pipeline(k_override: int | None = None) -> dict:
    df = data.load_data()
    df = data.clean_data(df)

    rfm = features.compute_rfm(df)
    print(f"\nRFM computed for {len(rfm)} customers")

    # Model features: log transform + scaling
    X = features.build_feature_matrix(rfm)
    X_scaled, scaler = features.scale_features(X)

    # K grid for silhouette; use forced k if provided
    if k_override is not None:
        k_best = int(k_override)
        scores = pd.DataFrame([{"k": k_best}])
        print(f"\nUsing forced k={k_best}")
    else:
        scores = cluster.kmeans_scores(X_scaled)
        k_best = cluster.pick_best_k(scores)
        print(f"\nSelected best k = {k_best}")

    km, labels = cluster.fit_kmeans(X_scaled, k_best)
    names = cluster.name_clusters(rfm, labels, k_best)
    seg_table = cluster.segment_report(rfm, labels, names)

    print_report(scores, k_best, seg_table)

    # PCA on scaled features for visualization
    pca, pca_df = features.fit_pca(X_scaled)

    # Visualizations
    if not k_override:
        visualize.plot_silhouette(scores)
    visualize.plot_pca_scatter(pca_df, labels, names, k_best)
    visualize.plot_segment_summary(seg_table)

    # Save segment summary CSV
    out_csv = config.OUTPUTS_DIR / "segment_summary.csv"
    seg_table.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")

    return {
        "df": df,
        "rfm": rfm,
        "X": X,
        "X_scaled": X_scaled,
        "scores": scores,
        "k": k_best,
        "labels": labels,
        "names": names,
        "segment_table": seg_table,
        "pca": pca,
        "pca_df": pca_df,
    }


def print_report(scores: pd.DataFrame, best_k: int, segment_table: pd.DataFrame) -> None:
    report.print_report(scores, best_k, segment_table)


def main() -> None:
    parser = argparse.ArgumentParser(description="RFM customer segmentation pipeline")
    parser.add_argument("--k", type=int, default=None,
                        help="Force a specific K (skip grid search)")
    args = parser.parse_args()
    run_pipeline(args.k)


if __name__ == "__main__":
    main()
