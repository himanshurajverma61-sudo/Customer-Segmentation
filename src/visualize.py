"""Visualizations: elbow/silhouette, PCA scatter per K, segment summary bars."""

import pandas as pd

from . import config


def plot_silhouette(scores: pd.DataFrame) -> None:
    """Elbow (inertia) + silhouette line plot vs K."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(scores["k"], scores["inertia"], marker="o")
    ax.set_xlabel("K")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow method: Inertia vs K")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(scores["k"], scores["silhouette"], marker="o", color="tab:green")
    ax.set_xlabel("K")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Silhouette score vs K")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = config.OUTPUTS_DIR / "silhouette.png"
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")
    plt.close(fig)


def plot_pca_scatter(
    pca_df: pd.DataFrame, labels: pd.Series, names: dict, k: int
) -> None:
    """PCA scatter colored by cluster for the selected K."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))

    scatter = ax.scatter(
        pca_df["PC1"], pca_df["PC2"], c=labels.values, cmap="tab10", s=20, alpha=0.7
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"Customer segments (K={k}) — PCA scatter")
    ax.grid(True, alpha=0.3)

    handles = []
    for c in sorted(labels.unique()):
        handles.append(
            plt.Line2D(
                [], [], marker="o", linestyle="", color=f"C{c}",
                label=f"{c}: {names.get(int(c), 'Other')}"
            )
        )
    ax.legend(handles=handles, title="Clusters", loc="best", fontsize=8)

    fig.tight_layout()
    path = config.OUTPUTS_DIR / f"segments_k{k}.png"
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")
    plt.close(fig)


def plot_segment_summary(segment_table: pd.DataFrame) -> None:
    """Paired horizontal bars: customer share vs revenue share per segment.

    Uses two shades of green matching the reference portfolio image, with
    percentage labels at the end of each bar.
    """
    import matplotlib.pyplot as plt

    table = segment_table.sort_values("cluster")
    labels = [f"C{c}: {n}" for c, n in zip(table["cluster"], table["name"])]
    cust = table["share_pct"].values
    rev = table["revenue_share_pct"].values
    y = range(len(table))

    fig, ax = plt.subplots(figsize=(9, max(4, 0.6 * len(table))))

    bar_h = 0.38
    ax.barh(
        [i + bar_h / 2 for i in y],
        cust,
        bar_h,
        label="Customer share (%)",
        color="#2ca02c",  # green
    )
    ax.barh(
        [i - bar_h / 2 for i in y],
        rev,
        bar_h,
        label="Revenue share (%)",
        color="#1a9e6a",  # teal-green
    )

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Share (%)")
    ax.set_title("Customer share vs revenue share per segment")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()  # top segment first

    max_val = max(cust.max(), rev.max()) if len(cust) else 1
    pad = max_val * 0.02
    for i, (cv, rv) in enumerate(zip(cust, rev)):
        ax.text(
            cv + pad,
            i + bar_h / 2,
            f"{cv:.0f}%",
            va="center",
            fontsize=8,
            color="#2ca02c",
        )
        ax.text(
            rv + pad,
            i - bar_h / 2,
            f"{rv:.0f}%",
            va="center",
            fontsize=8,
            color="#1a9e6a",
        )

    fig.tight_layout()
    path = config.OUTPUTS_DIR / "segment_summary.png"
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")
    plt.close(fig)
