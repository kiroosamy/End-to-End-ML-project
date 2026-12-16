from pathlib import Path
import json
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.base_preprocessor import (
    CLUST_CAT_FEATURES,
    CLUST_NUM_FEATURES,
    add_base_features,
    build_preprocessor,
    load_and_clean_base,
)

# ----------------------------- Config ---------------------------------
SEED = 42
SAMPLE_SIZE = 20_000          # subset used for hyperparameter tuning & training DBSCAN
PCA_VARIANCE = 0.95           # variance kept before DBSCAN
EPS_GRID = np.round(np.arange(1.5, 4.01, 0.50), 2)
MIN_SAMPLES_GRID = [10, 20, 40, 80]
MAX_NOISE_RATIO = 0.50        # reject configs that label >50% as noise
MIN_CLUSTERS = 2
MAX_CLUSTERS = 15             # reject over-fragmented results
SIL_SAMPLE = 10_000           # silhouette is O(n^2), so subsample it

PROJECT_ROOT = Path(__file__).resolve().parent
OUT_DIR = PROJECT_ROOT / "outputs" / "clustering" / "dbscan"
ART_DIR = PROJECT_ROOT / "artifacts" / "clustering"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

# Leakage audit: BookingChanges is post-booking (see POST_BOOKING_COLS) -> drop
NUM_FEATURES = [c for c in CLUST_NUM_FEATURES if c != "BookingChanges"]
CAT_FEATURES = CLUST_CAT_FEATURES


# ----------------------------- Helpers --------------------------------
def evaluate_labels(X_sampled: np.ndarray, labels: np.ndarray) -> dict:
    """Internal metrics computed on non-noise points only."""
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    res = {
        "n_clusters": n_clusters,
        "noise_ratio": float(1 - mask.mean()),
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
    }
    if n_clusters >= 2:
        res["silhouette"] = silhouette_score(
            X_sampled[mask], labels[mask],
            sample_size=min(SIL_SAMPLE, mask.sum()), random_state=SEED,
        )
        res["davies_bouldin"] = davies_bouldin_score(X_sampled[mask], labels[mask])
    return res


def run_dbscan(X_sampled, eps, min_samples):
    t0 = time.time()
    model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = model.fit_predict(X_sampled)
    return model, labels, time.time() - t0


def plot_k_distance(X_sampled, k, path):
    nn = NearestNeighbors(n_neighbors=k).fit(X_sampled)
    dists, _ = nn.kneighbors(X_sampled)
    kd = np.sort(dists[:, -1])
    plt.figure(figsize=(7, 4))
    plt.plot(kd)
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"Distance to {k}-th nearest neighbor")
    plt.title(f"k-distance plot (k={k}) - elbow suggests eps")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def assign_all_points(model: DBSCAN, X_sample, X_all, eps) -> np.ndarray:
    """DBSCAN has no predict(): label each point by its nearest core point
    if within eps, else noise (-1). Used for the rest of the dataset."""
    core_X = X_sample[model.core_sample_indices_]
    core_labels = model.labels_[model.core_sample_indices_]
    nn = NearestNeighbors(n_neighbors=1).fit(core_X)
    dist, idx = nn.kneighbors(X_all)
    labels = core_labels[idx[:, 0]].copy()
    labels[dist[:, 0] > eps] = -1
    return labels


# ------------------------------- Main ---------------------------------
def main():
    # 1. Data + preprocessing (clustering is unsupervised: no target used)
    df = add_base_features(load_and_clean_base(remove_extreme_adr=False))
    print("Rows after cleaning:", len(df))

    preprocessor = build_preprocessor(
        NUM_FEATURES, CAT_FEATURES, scale_numeric=True,
        max_categories=10, min_frequency=0.01,
    )
    X_enc = preprocessor.fit_transform(df)
    print("Encoded shape:", X_enc.shape)

    # 2. PCA to counter high-dimensional distance concentration
    pca = PCA(n_components=PCA_VARIANCE, random_state=SEED)
    X_all = pca.fit_transform(X_enc)
    print(f"PCA components kept: {pca.n_components_} "
          f"({pca.explained_variance_ratio_.sum():.1%} variance)")

    # 3. Sample used for tuning / fitting DBSCAN
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(df), size=min(SAMPLE_SIZE, len(df)), replace=False)
    X_sampled = X_all[idx]
    df_s = df.iloc[idx].reset_index(drop=True)

    # 4. Baseline (sklearn defaults) - full dataset
    base_model, base_labels, base_time = run_dbscan(X_all, eps=0.5, min_samples=5)
    baseline = {"eps": 0.5, "min_samples": 5, "fit_time_s": base_time,
                **evaluate_labels(X_all, base_labels)}
    print("\nBASELINE:", baseline)

    # 5. k-distance plot (use a middle min_samples value)
    plot_k_distance(X_sampled, k=20, path=OUT_DIR / "k_distance.png")

    # 6. Grid search with UNSUPERVISED criteria only
    rows = []
    for ms in MIN_SAMPLES_GRID:
        for eps in EPS_GRID:
            _, labels, t = run_dbscan(X_sampled, eps, ms)
            m = evaluate_labels(X_sampled, labels)
            rows.append({"eps": eps, "min_samples": ms, "fit_time_s": t, **m})
            print(f"eps={eps:<5} ms={ms:<3} clusters={m['n_clusters']:<3} "
                  f"noise={m['noise_ratio']:.2%} sil={m['silhouette']:.3f}")
    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / "dbscan_grid_results.csv", index=False)

    # Selection criterion: max silhouette subject to sanity constraints
    valid = results[
        (results["n_clusters"] >= MIN_CLUSTERS)
        & (results["n_clusters"] <= MAX_CLUSTERS)
        & (results["noise_ratio"] <= MAX_NOISE_RATIO)
    ].dropna(subset=["silhouette"])
    if valid.empty:
        raise RuntimeError("No valid config found - widen EPS_GRID / relax constraints.")
    best = valid.sort_values("silhouette", ascending=False).iloc[0]
    best_eps, best_ms = float(best["eps"]), int(best["min_samples"])
    print("\nBEST:", best.to_dict())

    # 7. Final fit with best params on sample data then assign labels to full dataset
    model, labels_s, final_time = run_dbscan(X_sampled, best_eps, best_ms)
    labels_all = assign_all_points(model, X_sampled,X_all,best_eps)
    labels_all[idx] = labels_s
    df["Cluster"] = labels_all
    df_s["Cluster"] = labels_s

    # Evaluate final model on the full dataset
    final_metrics = evaluate_labels(X_all, labels_all)

    print("\nFULL DATASET RESULTS:")
    print(final_metrics)

    # 8. Comparison table (baseline vs tuned)
    comp = pd.DataFrame([
        {"config": "baseline", **baseline},
        {"config": "tuned", "eps": best_eps, "min_samples": best_ms,
         "fit_time_s": final_time, **final_metrics},
    ])
    comp.to_csv(OUT_DIR / "dbscan_baseline_vs_tuned.csv", index=False)
    print("\n", comp.round(3).to_string(index=False))

    # 9. Heatmap of the grid (silhouette)
    pivot = results.pivot(index="min_samples", columns="eps", values="silhouette")
    plt.figure(figsize=(10, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis")
    plt.title("DBSCAN silhouette (non-noise points)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "grid_silhouette_heatmap.png", dpi=200)
    plt.close()

    # 10. 2D PCA visualization of the clusters
    plt.figure(figsize=(8, 6))
    noise = labels_s == -1
    plt.scatter(X_sampled[noise, 0], X_sampled[noise, 1], c="lightgrey", s=4, label="Noise")
    sc = plt.scatter(X_sampled[~noise, 0], X_sampled[~noise, 1], c=labels_s[~noise],
                     cmap="tab10", s=5)
    plt.legend(*sc.legend_elements(), title="Cluster", loc="best", fontsize=8)
    plt.xlabel("PC1"); plt.ylabel("PC2")
    plt.title(f"DBSCAN (eps={best_eps}, min_samples={best_ms})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "dbscan_pca_2d.png", dpi=200)
    plt.close()

    # 11. Cluster interpretation (profiles on the full labelled data)
    num_profile = df.groupby("Cluster")[NUM_FEATURES].mean().round(2)
    num_profile["size"] = df.groupby("Cluster").size()
    cat_profile = df.groupby("Cluster")[CAT_FEATURES].agg(lambda s: s.mode().iloc[0])
    profile = num_profile.join(cat_profile)
    profile.to_csv(OUT_DIR / "dbscan_cluster_profiles.csv")
    print("\nCluster profiles (-1 = noise):\n", profile.to_string())

    # 12. Save artifacts + best config
    joblib.dump(
        {"preprocessor": preprocessor, "pca": pca, "dbscan": model,
         "X_fit": X_sampled, "eps": best_eps, "min_samples": best_ms},
        ART_DIR / "dbscan_artifacts.joblib",
    )
    with open(OUT_DIR / "dbscan_best_config.json", "w") as f:
        json.dump({"eps": best_eps, "min_samples": best_ms,
                   "pca_variance": PCA_VARIANCE, "sample_size": len(X_sampled),
                   "criterion": "max silhouette, noise<=50%, 2<=clusters<=15",
                   "seed": SEED, "dropped_features": ["BookingChanges"]}, f, indent=2)


if __name__ == "__main__":
    main()