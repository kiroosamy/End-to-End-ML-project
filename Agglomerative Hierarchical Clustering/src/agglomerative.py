"""Agglomerative Hierarchical Clustering experiments.

Run from the src/ folder:
    python agglomerative.py
    python agglomerative.py --sample-size 3000
    python agglomerative.py --linkage ward --metric euclidean --k 4

The grid search evaluates k=2..8 for each linkage/metric combination.
The automatic selection balances Silhouette and Davies-Bouldin ranks and
filters out configurations with very small or overly dominant clusters.
"""

import argparse
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score

from base_preprocessor import (
    PROJECT_ROOT,
    build_clustering_preprocessor,
    load_clustering_data,
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clustering"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
K_RANGE = range(2, 9)

# Ward supports Euclidean distance only.
CONFIGS = [
    ("ward", "euclidean"),
    ("complete", "euclidean"),
    ("average", "euclidean"),
    ("complete", "manhattan"),
    ("average", "manhattan"),
]

# Practical cluster-size constraints for interpretable segmentation.
MIN_CLUSTER_PCT = 5.0
MAX_CLUSTER_PCT = 80.0


def prepare_sample(sample_size: int):
    """Preprocess the data, then draw a reproducible sample."""
    df = load_clustering_data()
    X_full = build_clustering_preprocessor().fit_transform(df)

    n = min(sample_size, len(df))
    idx = np.sort(
        np.random.default_rng(RANDOM_STATE).choice(len(df), n, replace=False)
    )

    print(
        f"Full clustering data: {len(df):,} rows | "
        f"sample: {n:,} rows | features: {X_full.shape[1]}"
    )
    return df.iloc[idx].copy(), X_full[idx]
def run_grid(X: np.ndarray, configs=CONFIGS, k_range=K_RANGE):
    """Run every requested configuration and return metrics and labels."""
    rows = []
    labels_store = {}

    for linkage_name, metric in configs:
        for k in k_range:
            start = time.perf_counter()

            model = AgglomerativeClustering(
                n_clusters=k,
                linkage=linkage_name,
                metric=metric,
            )
            labels = model.fit_predict(X)
            fit_time = time.perf_counter() - start

            sizes = np.bincount(labels, minlength=k) / len(labels) * 100

            # Evaluate Silhouette using the same distance metric as clustering.
            # Davies-Bouldin is centroid-based and uses Euclidean geometry.
            silhouette = silhouette_score(X, labels, metric="euclidean")
            db_index = davies_bouldin_score(X, labels)

            row = {
                "linkage": linkage_name,
                "metric": metric,
                "k": k,
                "silhouette": silhouette,
                "davies_bouldin": db_index,
                "min_cluster_pct": sizes.min(),
                "max_cluster_pct": sizes.max(),
                "fit_time_s": fit_time,
            }
            rows.append(row)
            labels_store[(linkage_name, metric, k)] = labels

            print(
                f"  {linkage_name:<8} {metric:<9} k={k} "
                f"sil={silhouette:.4f} db={db_index:.4f} "
                f"smallest={sizes.min():.2f}% "
                f"largest={sizes.max():.2f}% ({fit_time:.1f}s)"
            )

    return pd.DataFrame(rows), labels_store


def rank_configurations(results: pd.DataFrame) -> pd.DataFrame:
    """Rank valid configurations using both internal metrics."""
    required = {
        "linkage",
        "metric",
        "k",
        "silhouette",
        "davies_bouldin",
        "min_cluster_pct",
        "max_cluster_pct",
    }
    missing = required.difference(results.columns)
    if missing:
        raise ValueError(f"Results CSV is missing columns: {sorted(missing)}")

    ranked = results.copy()
    ranked["valid"] = (
        (ranked["min_cluster_pct"] >= MIN_CLUSTER_PCT)
        & (ranked["max_cluster_pct"] <= MAX_CLUSTER_PCT)
    )

    ranked["silhouette_rank"] = np.nan
    ranked["davies_bouldin_rank"] = np.nan

    valid_mask = ranked["valid"]

    # Higher Silhouette is better.
    ranked.loc[valid_mask, "silhouette_rank"] = (
        ranked.loc[valid_mask, "silhouette"]
        .rank(ascending=False, method="average")
    )

    # Lower Davies-Bouldin is better.
    ranked.loc[valid_mask, "davies_bouldin_rank"] = (
        ranked.loc[valid_mask, "davies_bouldin"]
        .rank(ascending=True, method="average")
    )

    ranked["average_rank"] = (
        ranked["silhouette_rank"] + ranked["davies_bouldin_rank"]
    ) / 2

    # Invalid rows remain in the report but cannot be selected.
    ranked = ranked.sort_values(
        ["valid", "average_rank", "silhouette", "davies_bouldin"],
        ascending=[False, True, False, True],
        na_position="last",
    ).reset_index(drop=True)

    return ranked

def pick_default(results: pd.DataFrame) -> pd.Series:
    """Select the best valid configuration using both metrics."""
    ranked = rank_configurations(results)
    valid = ranked[ranked["valid"]]

    if valid.empty:
        raise ValueError(
            "No configuration satisfies the cluster-size constraints "
            f"(minimum cluster >= {MIN_CLUSTER_PCT}% and maximum cluster "
            f"<= {MAX_CLUSTER_PCT}%). Review the constraints or results."
        )

    return valid.iloc[0]


def plot_scores(results: pd.DataFrame) -> None:
    """Plot Silhouette and Davies-Bouldin across k."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for (linkage_name, metric), group in results.groupby(
        ["linkage", "metric"], sort=False
    ):
        group = group.sort_values("k")
        label = f"{linkage_name}-{metric}"

        axes[0].plot(
            group["k"], group["silhouette"], marker="o", label=label
        )
        axes[1].plot(
            group["k"], group["davies_bouldin"], marker="o", label=label
        )

    axes[0].set_title("Silhouette Score (higher is better)")
    axes[1].set_title("Davies-Bouldin Index (lower is better)")

    for ax in axes:
        ax.set_xlabel("Number of clusters (k)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "agglomerative_scores.png", dpi=200)
    plt.close()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=5000)
    parser.add_argument("--linkage", choices=["ward", "complete", "average"])
    parser.add_argument("--metric", choices=["euclidean", "manhattan"])
    parser.add_argument("--k", type=int)
    args = parser.parse_args()

    if args.sample_size < 2:
        parser.error("--sample-size must be at least 2")

    # Ward only supports Euclidean distance.
    if args.linkage == "ward" and args.metric not in (None, "euclidean"):
        parser.error("Ward linkage supports only the euclidean metric.")

    if any(v is not None for v in (args.linkage, args.metric, args.k)):
        if not all(v is not None for v in (args.linkage, args.metric, args.k)):
            parser.error(
                "To force a configuration, provide --linkage, --metric, and --k together."
            )
        if args.k not in K_RANGE:
            parser.error("--k must be between 2 and 8.")

    df_sample, X = prepare_sample(args.sample_size)

    print("\nRunning grid search (linkage x metric x k)...")
    results, labels_store = run_grid(X)

    results_path = OUTPUT_DIR / "agglomerative_results.csv"
    results.round(6).to_csv(results_path, index=False)
    plot_scores(results)

    ranked_results = rank_configurations(results)
    ranked_path = OUTPUT_DIR / "agglomerative_ranked_results.csv"
    ranked_results.round(6).to_csv(ranked_path, index=False)

    display_columns = [
        "linkage",
        "metric",
        "k",
        "silhouette",
        "davies_bouldin",
        "min_cluster_pct",
        "max_cluster_pct",
        "silhouette_rank",
        "davies_bouldin_rank",
        "average_rank",
        "valid",
    ]

    print("\n=== Multi-metric configuration ranking ===")
    print(ranked_results[display_columns].round(4).to_string(index=False))

    if args.linkage is not None:
        key = (args.linkage, args.metric, args.k)
        if key not in labels_store:
            raise ValueError(f"Requested configuration was not evaluated: {key}")
        print(f"\nUsing manually requested configuration: {key}")
    else:
        best = pick_default(results)
        key = (best["linkage"], best["metric"], int(best["k"]))
        print(f"\nAutomatically selected configuration: {key}")
        print(f"Silhouette: {best['silhouette']:.4f}")
        print(f"Davies-Bouldin: {best['davies_bouldin']:.4f}")
        print(f"Smallest cluster: {best['min_cluster_pct']:.2f}%")
        print(f"Largest cluster: {best['max_cluster_pct']:.2f}%")
        print(f"Average rank: {best['average_rank']:.2f}")

    df_out = df_sample.copy()
    df_out["Cluster"] = labels_store[key]
    df_out.to_csv(
        OUTPUT_DIR / "agglomerative_labels.csv",
        index=True,
        index_label="row_id",
    )

    print(f"\nSaved: {results_path}")
    print(f"Saved: {ranked_path}")
    print(f"Saved: {OUTPUT_DIR / 'agglomerative_scores.png'}")
    print(f"Saved: {OUTPUT_DIR / 'agglomerative_labels.csv'}")
    print(f"Labels configuration: {key}")


if __name__ == "__main__":
    main()
