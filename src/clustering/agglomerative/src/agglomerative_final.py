"""Final Agglomerative clustering analysis.

Run from the src/ folder AFTER running:
    python agglomerative.py

The final configuration is selected from agglomerative_results.csv using
the same multi-metric ranking and cluster-size constraints as agglomerative.py.
"""

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from agglomerative import (
    OUTPUT_DIR,
    RANDOM_STATE,
    pick_default,
    rank_configurations,
)
from base_preprocessor import (
    CLUST_CAT_FEATURES,
    CLUST_NUM_FEATURES,
    CLUST_PROFILE_ONLY_FEATURES,
    PROJECT_ROOT,
    build_clustering_preprocessor,
    load_clustering_data,
)

SAMPLE_SIZE = 5000

# Keep the baseline fixed so the comparison is reproducible.
BASELINE = {
    "n_clusters": 2,
    "linkage": "ward",
    "metric": "euclidean",
}

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering"


def fit_and_evaluate(X: np.ndarray, config: dict):
    """Fit one configuration and calculate its evaluation metrics."""
    start = time.perf_counter()

    model = AgglomerativeClustering(**config)
    labels = model.fit_predict(X)

    fit_seconds = time.perf_counter() - start
    sizes = np.bincount(labels, minlength=config["n_clusters"]) / len(X) * 100

    row = {
        "n_clusters": config["n_clusters"],
        "linkage": config["linkage"],
        "metric": config["metric"],
        "silhouette": silhouette_score(X, labels, metric="euclidean"),
        "davies_bouldin": davies_bouldin_score(X, labels),
        "min_cluster_pct": sizes.min(),
        "max_cluster_pct": sizes.max(),
        "fit_time_s": fit_seconds,
    }

    return model, labels, row

def load_selected_configuration() -> tuple[dict, pd.DataFrame]:
    """Load grid-search results and select the best valid configuration."""
    results_path = OUTPUT_DIR / "agglomerative_results.csv"

    if not results_path.exists():
        raise FileNotFoundError(
            f"{results_path} was not found. Run python agglomerative.py first."
        )

    results = pd.read_csv(results_path)
    ranked = rank_configurations(results)

    ranked_path = OUTPUT_DIR / "agglomerative_ranked_results.csv"
    ranked.round(6).to_csv(ranked_path, index=False)

    best = pick_default(results)

    final_config = {
        "n_clusters": int(best["k"]),
        "linkage": str(best["linkage"]),
        "metric": str(best["metric"]),
    }

    print("\n=== Automatically selected final configuration ===")
    print(final_config)
    print(f"Silhouette: {best['silhouette']:.4f}")
    print(f"Davies-Bouldin: {best['davies_bouldin']:.4f}")
    print(f"Smallest cluster: {best['min_cluster_pct']:.2f}%")
    print(f"Largest cluster: {best['max_cluster_pct']:.2f}%")
    print(f"Average rank: {best['average_rank']:.2f}")

    return final_config, ranked


def create_pca_plot(X, labels, final_config):
    """Create a 2D PCA visualization; PCA is not used for clustering."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pca.fit_transform(X)
    variance = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(9, 6))

    for cluster_id in sorted(np.unique(labels)):
        mask = labels == cluster_id
        plt.scatter(
            points[mask, 0],
            points[mask, 1],
            s=7,
            alpha=0.5,
            label=f"Cluster {cluster_id}",
        )

    plt.xlabel(f"PC1 ({variance[0]:.1f}% variance)")
    plt.ylabel(f"PC2 ({variance[1]:.1f}% variance)")
    plt.title(
        f"Agglomerative ({final_config['linkage']}, "
        f"k={final_config['n_clusters']}, "
        f"{final_config['metric']}) - PCA projection"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "agglomerative_pca.png", dpi=200)
    plt.close()

    return variance

def create_dendrogram(X, final_config):
    """Create a truncated dendrogram using the selected linkage and metric."""
    linkage_name = final_config["linkage"]
    metric = final_config["metric"]
    k = final_config["n_clusters"]

    # scipy uses 'cityblock' as the name for Manhattan distance.
    scipy_metric = "cityblock" if metric == "manhattan" else metric

    # Ward linkage is valid only with Euclidean distance.
    if linkage_name == "ward" and scipy_metric != "euclidean":
        raise ValueError("Ward linkage requires Euclidean distance.")

    Z = linkage(
        X,
        method=linkage_name,
        metric=scipy_metric,
    )

    # Draw a cut between the merge that leaves k+1 clusters
    # and the merge that leaves k clusters.
    cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2

    plt.figure(figsize=(13, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        color_threshold=cut,
        leaf_rotation=90,
        show_leaf_counts=True,
    )
    plt.axhline(cut, linestyle="--", color="gray")
    plt.title(
        f"Dendrogram ({linkage_name}, k={k}, {metric}) "
        f"- {len(X):,} booking sample"
    )
    plt.ylabel("Merge distance")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "agglomerative_dendrogram.png", dpi=200)
    plt.close()

def create_cluster_profiles(sample: pd.DataFrame, labels: np.ndarray):
    """Save numeric and categorical descriptions of the discovered clusters."""
    profiled_sample = sample.copy()
    profiled_sample["Cluster"] = labels
    groups = profiled_sample.groupby("Cluster")

    numeric_features = [
        col
        for col in CLUST_NUM_FEATURES
        if not col.startswith("ArrivalMonth")
    ]
    numeric_features += [
        col
        for col in CLUST_PROFILE_ONLY_FEATURES
        if col not in numeric_features
    ]

    profile = groups[numeric_features].mean()
    profile.insert(0, "size", groups.size())
    profile.insert(1, "pct", groups.size() / len(profiled_sample) * 100)
    profile.round(2).to_csv(
        OUTPUT_DIR / "agglomerative_profile_numeric.csv"
    )

    print("\n=== Numeric cluster profiles ===")
    print(profile.round(2).T.to_string())

    tables = []
    categorical_features = list(dict.fromkeys(
        CLUST_CAT_FEATURES + ["ArrivalDateMonth"]
    ))

    for column in categorical_features:
        table = (
            pd.crosstab(
                profiled_sample["Cluster"],
                profiled_sample[column],
                normalize="index",
            )
            * 100
        )
        table = (
            table.stack()
            .rename("pct")
            .reset_index()
            .rename(columns={column: "value"})
        )
        table.insert(1, "feature", column)
        tables.append(table)

    if tables:
        pd.concat(tables, ignore_index=True).round(2).to_csv(
            OUTPUT_DIR / "agglomerative_profile_categorical.csv",
            index=False,
        )

    return profiled_sample

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Select the final configuration from the completed grid search.
    final_config, ranked_results = load_selected_configuration()

    # Recreate exactly the same sample used by agglomerative.py.
    df = load_clustering_data()
    preprocessor = build_clustering_preprocessor()
    X_full = preprocessor.fit_transform(df)

    n = min(SAMPLE_SIZE, len(df))
    indices = np.sort(
        np.random.default_rng(RANDOM_STATE).choice(
            len(df), n, replace=False
        )
    )
    sample = df.iloc[indices].copy()
    X = X_full[indices]

    # Evaluate baseline and selected optimized configuration on same X.
    _, _, baseline_row = fit_and_evaluate(X, BASELINE)
    model, labels, final_row = fit_and_evaluate(X, final_config)

    comparison = pd.DataFrame([
        {"stage": "baseline", **baseline_row},
        {"stage": "optimized", **final_row},
    ])

    comparison.to_csv(
        OUTPUT_DIR / "agglomerative_baseline_vs_optimized.csv",
        index=False,
    )

    print("\n=== Baseline vs Optimized ===")
    print(comparison.round(4).to_string(index=False))

    # Visualizations and cluster interpretation.
    variance = create_pca_plot(X, labels, final_config)
    create_dendrogram(X, final_config)
    profiled_sample = create_cluster_profiles(sample, labels)

    # Save labels and reusable artifacts.
    profiled_sample.to_csv(
        OUTPUT_DIR / "agglomerative_labels.csv",
        index=True,
        index_label="row_id",
    )

    joblib.dump(
        model,
        ARTIFACT_DIR / "agglomerative_model.joblib",
    )
    joblib.dump(
        preprocessor,
        ARTIFACT_DIR / "preprocessor.joblib",
    )

    config_to_save = {
        **final_config,
        "sample_size": n,
        "random_state": RANDOM_STATE,
        "selection_method": (
            "Average rank of Silhouette (descending) and "
            "Davies-Bouldin (ascending), after cluster-size filtering"
        ),
        "minimum_cluster_pct": 5.0,
        "maximum_cluster_pct": 80.0,
    }

    config_path = ARTIFACT_DIR / "agglomerative_config.json"
    config_path.write_text(
        json.dumps(config_to_save, indent=2),
        encoding="utf-8",
    )

    print(
        f"\nPCA explained variance (first 2 components): "
        f"{variance.sum():.2f}%"
    )
    print(f"Outputs: {OUTPUT_DIR}")
    print(f"Artifacts: {ARTIFACT_DIR}")
    print(f"Selected configuration: {final_config}")


if __name__ == "__main__":
    main()
