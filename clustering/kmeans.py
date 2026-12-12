
from pathlib import Path
import sys
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.model_selection import ParameterGrid


# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "clustering"
PLOTS_DIR = OUTPUT_DIR / "plots"
RESULTS_DIR = OUTPUT_DIR / "results"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))

from src.base_preprocessor import (
    load_and_clean_base,
    add_base_features,
    build_preprocessor,
)


# 2. CONFIGURATION

RANDOM_STATE = 42
SILHOUETTE_SAMPLE_SIZE = 30000

BASELINE_PARAMS = {
    "n_clusters": 3,
    "init": "k-means++",
    "n_init": 10,
    "max_iter": 500,
}


# 3. SELECTED FEATURES

NUM_FEATURES = [
    "LeadTime",
    "ADR",
    "TotalNights",
    "TotalGuests",
    "Children",
    "TotalOfSpecialRequests",
    "IsRepeatedGuest",
    "PrevCancelRatio",
    "RequiredCarParkingSpaces",
    "ArrivalMonthSin",
    "ArrivalMonthCos",
]

CAT_FEATURES = [
    "MarketSegment",
    "CustomerType",
    "DepositType",
    "Meal",
]


# 4. PREPARE DATA

def prepare_data():

    df = load_and_clean_base()

    df = add_base_features(df)

    selected_features = NUM_FEATURES + CAT_FEATURES

    missing_features = [
        col for col in selected_features if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features in dataset: {missing_features}"
        )

    clustering_df = df[selected_features].copy()

    return df, clustering_df


# 5. PREPROCESS DATA

def preprocess_data(clustering_df):

    preprocessor = build_preprocessor(
        num_features=NUM_FEATURES,
        cat_features=CAT_FEATURES,
        scale_numeric=True,
        max_categories=20,
        min_frequency=0.01,
    )

    X = preprocessor.fit_transform(clustering_df)

    X = np.asarray(X, dtype=np.float64)

    return X, preprocessor


# 6. EVALUATE CLUSTERING

def evaluate_clustering(X, labels, model, elapsed_time):

    number_of_clusters = len(np.unique(labels))

    if number_of_clusters < 2:

        return {
            "Silhouette": np.nan,
            "Davies_Bouldin": np.nan,
            "Calinski_Harabasz": np.nan,
            "Inertia": model.inertia_,
            "Clusters": number_of_clusters,
            "Training_Time_Seconds": elapsed_time,
        }

    sample_size = min(SILHOUETTE_SAMPLE_SIZE, len(X))

    silhouette = silhouette_score(
        X,
        labels,
        sample_size=sample_size,
        random_state=RANDOM_STATE,
    )

    return {
        "Silhouette": silhouette,
        "Davies_Bouldin": davies_bouldin_score(X, labels),
        "Calinski_Harabasz": calinski_harabasz_score(X, labels),
        "Inertia": model.inertia_,
        "Clusters": number_of_clusters,
        "Training_Time_Seconds": elapsed_time,
    }


# 7. BASELINE MODEL

def run_baseline(X):

    model = KMeans(
        **BASELINE_PARAMS,
        random_state=RANDOM_STATE,
    )

    start_time = time.time()

    labels = model.fit_predict(X)

    elapsed_time = time.time() - start_time

    metrics = evaluate_clustering(
        X,
        labels,
        model,
        elapsed_time,
    )

    return model, labels, metrics


# 8. HYPERPARAMETER TUNING

def tune_kmeans(X):

    param_grid = {
        "n_clusters": list(range(2, 11)),
        "n_init": [10, 20],
    }

    candidates = list(ParameterGrid(param_grid))

    tuning_results = []

    best_score = -np.inf
    best_model = None
    best_labels = None
    best_params = None
    best_time = None

    for params in candidates:

        model = KMeans(
            **params,
            init="k-means++",
            max_iter=500,
            random_state=RANDOM_STATE,
        )

        start_time = time.time()

        labels = model.fit_predict(X)

        elapsed_time = time.time() - start_time

        metrics = evaluate_clustering(
            X,
            labels,
            model,
            elapsed_time,
        )

        result = {
            **params,
            **metrics,
        }

        tuning_results.append(result)

        score = metrics["Silhouette"]

        if not np.isnan(score) and score > best_score:

            best_score = score
            best_model = model
            best_labels = labels
            best_params = params
            best_time = elapsed_time

    tuning_df = pd.DataFrame(tuning_results)

    tuning_df.to_csv(
        RESULTS_DIR / "kmeans_tuning_results.csv",
        index=False,
    )

    if best_model is None:

        raise RuntimeError(
            "Tuning did not produce a valid clustering solution."
        )

    with open(
        RESULTS_DIR / "kmeans_best_params.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(best_params, file, indent=4)

    return (
        best_model,
        best_labels,
        best_params,
        tuning_df,
        best_time,
    )


# 9. COMPARE BASELINE AND TUNED RESULTS

def compare_results(baseline_metrics, tuned_metrics):

    comparison = pd.DataFrame(
        [
            {
                "Model": "Baseline K-Means",
                **baseline_metrics,
            },
            {
                "Model": "Tuned K-Means",
                **tuned_metrics,
            },
        ]
    )

    comparison.to_csv(
        RESULTS_DIR / "kmeans_baseline_vs_tuned.csv",
        index=False,
    )

    return comparison


# 10. CREATE CLUSTER PROFILES

def create_cluster_profiles(df, labels):

    profile_df = df.copy()

    profile_df["Cluster"] = labels

    numerical_profiles = (
        profile_df
        .groupby("Cluster")[NUM_FEATURES]
        .mean()
        .round(2)
    )

    categorical_profiles = (
        profile_df
        .groupby("Cluster")[CAT_FEATURES]
        .agg(
            lambda column: (
                column.mode().iloc[0]
                if not column.mode().empty
                else "Unknown"
            )
        )
    )

    cluster_sizes = (
        profile_df["Cluster"]
        .value_counts()
        .sort_index()
        .rename("Number_of_Bookings")
        .to_frame()
    )

    cluster_sizes["Percentage"] = (
        cluster_sizes["Number_of_Bookings"]
        / len(profile_df)
        * 100
    ).round(2)

    numerical_profiles.to_csv(
        RESULTS_DIR / "kmeans_numerical_profiles.csv"
    )

    categorical_profiles.to_csv(
        RESULTS_DIR / "kmeans_categorical_profiles.csv"
    )

    cluster_sizes.to_csv(
        RESULTS_DIR / "kmeans_cluster_sizes.csv"
    )

    return profile_df


# 11. SAVE CLUSTERED DATA

def save_clustered_data(df, labels):

    result_df = df.copy()

    result_df["Cluster"] = labels

    result_df.to_csv(
        RESULTS_DIR / "kmeans_clustered_data.csv",
        index=False,
    )


# 12. PLOT TUNING RESULTS

def plot_tuning_results(tuning_df):

    scores = (
        tuning_df
        .groupby("n_clusters")["Silhouette"]
        .max()
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        scores.index,
        scores.values,
        marker="o",
    )

    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Silhouette Score")
    plt.title("K-Means Hyperparameter Tuning")

    plt.xticks(scores.index)
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "kmeans_tuning_silhouette.png",
        dpi=300,
    )

    plt.close()


# 13. PCA VISUALIZATION

def plot_clusters_pca(X, labels):

    sample_size = min(30000, len(X))

    rng = np.random.default_rng(RANDOM_STATE)

    sample_indices = rng.choice(
        len(X),
        size=sample_size,
        replace=False,
    )

    X_sample = X[sample_indices]

    labels_sample = labels[sample_indices]

    pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    X_2d = pca.fit_transform(X_sample)

    plt.figure(figsize=(10, 7))

    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels_sample,
        cmap="viridis",
        s=10,
        alpha=0.6,
    )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.title("K-Means Clusters Visualized Using PCA")

    plt.colorbar(
        scatter,
        label="Cluster",
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "kmeans_pca_clusters.png",
        dpi=300,
    )

    plt.close()

    explained_variance = pca.explained_variance_ratio_

    pca_results = {
        "explained_variance_ratio": explained_variance.tolist(),
        "total_explained_variance": float(
            explained_variance.sum()
        ),
        "visualization_sample_size": int(sample_size),
    }

    with open(
        RESULTS_DIR / "kmeans_pca_explained_variance.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(pca_results, file, indent=4)


# 14. MAIN FUNCTION

def main():

    original_df, clustering_df = prepare_data()

    X, preprocessor = preprocess_data(clustering_df)

    baseline_model, baseline_labels, baseline_metrics = (
        run_baseline(X)
    )

    (
        tuned_model,
        tuned_labels,
        best_params,
        tuning_df,
        tuned_time,
    ) = tune_kmeans(X)

    tuned_metrics = evaluate_clustering(
        X,
        tuned_labels,
        tuned_model,
        tuned_time,
    )

    compare_results(
        baseline_metrics,
        tuned_metrics,
    )

    create_cluster_profiles(
        original_df,
        tuned_labels,
    )

    save_clustered_data(
        original_df,
        tuned_labels,
    )

    plot_tuning_results(tuning_df)

    plot_clusters_pca(
        X,
        tuned_labels,
    )

    # Save the trained model and fitted preprocessor.

    joblib.dump(
        tuned_model,
        RESULTS_DIR / "kmeans_model.pkl",
    )

    joblib.dump(
        preprocessor,
        RESULTS_DIR / "kmeans_preprocessor.pkl",
    )


# 15. RUN THE PROGRAM

if __name__ == "__main__":

    main()
