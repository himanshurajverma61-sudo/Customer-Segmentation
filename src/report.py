"""Console reporting helpers for clustering results."""

import pandas as pd


def print_report(scores: pd.DataFrame, best_k: int, segment_table: pd.DataFrame) -> None:
    """Print K-selection and segment summary to stdout."""
    print("\n=== Customer Segmentation Report ===\n")

    print("Silhouette scores across K:")
    print(scores.round(4).to_string(index=False))
    print(f"\nSelected K (max silhouette): {best_k}")

    print(f"\n=== Segment Summary (K={best_k}) ===")
    print(segment_table.round(2).to_string(index=False))

    # Insights
    print("\n=== Key Insights ===")
    if "revenue_share_pct" in segment_table.columns:
        biggest = segment_table.sort_values("revenue_share_pct", ascending=False).iloc[0]
        print(
            f"- Cluster {biggest['cluster']} ({biggest['name']}): "
            f"{biggest['share_pct']}% of customers, "
            f"{biggest['revenue_share_pct']}% of revenue."
        )
        high = segment_table[segment_table["name"].str.contains("high-value")]
        if len(high):
            h = high.iloc[0]
            print(
                f"- High-value customers: cluster {h['cluster']} "
                f"({h['share_pct']}% of customers, "
                f"{h['revenue_share_pct']}% of revenue)."
            )
        dormant = segment_table[segment_table["name"].str.contains("dormant")]
        if len(dormant):
            d = dormant.sort_values("median_recency_days", ascending=False).iloc[0]
            print(
                f"- Most dormant: cluster {d['cluster']} "
                f"(median recency {d['median_recency_days']} days)."
            )
