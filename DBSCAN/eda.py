from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from base_preprocessor import load_and_clean_base, add_base_features

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def print_overview(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"Total missing values: {df.isna().sum().sum()}")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    print(f"Numeric columns ({len(num_cols)}): {num_cols}")
    print(f"Categorical columns ({len(cat_cols)}): {cat_cols}")

    print("\n--- Numeric Summary (Key Columns) ---")
    key_num = [c for c in ["LeadTime", "ADR", "TotalNights", "TotalGuests", "PrevCancelRatio"] if c in df.columns]
    if key_num:
        print(df[key_num].describe().round(2))

    print("\n--- Categorical Cardinality (Justifies max_categories=20) ---")
    for col in cat_cols:
        print(f"  {col}: {df[col].nunique()} unique values")


def plot_classification_target(df: pd.DataFrame) -> None:
    if "IsCanceled" not in df.columns:
        return

    counts = df["IsCanceled"].value_counts().sort_index()
    ratios = df["IsCanceled"].value_counts(normalize=True).sort_index() * 100

    print("\n" + "=" * 60)
    print("2. CLASSIFICATION TARGET (IsCanceled)")
    print("=" * 60)
    for label in counts.index:
        status = "Canceled" if label == 1 else "Not Canceled"
        print(f"  {label} ({status}): {counts[label]:,} ({ratios[label]:.2f}%)")

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=["Not Canceled (0)", "Canceled (1)"], y=counts.values, color="#4C72B0", ax=ax)
    for i, (cnt, pct) in enumerate(zip(counts.values, ratios.values)):
        ax.text(i, cnt, f"{cnt:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10)
    ax.set_title("Booking Cancellation Distribution")
    ax.set_ylabel("Number of Bookings")
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_target_is_canceled.png", dpi=200)
    plt.close()


def plot_regression_target(df: pd.DataFrame) -> None:
    if "ADR" not in df.columns:
        return

    # Dynamic IQR bounds (same logic as base_preprocessor)
    q1 = df["ADR"].quantile(0.25)
    q3 = df["ADR"].quantile(0.75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    adr_clean = df.loc[(df["ADR"] >= 0) & (df["ADR"] <= upper_bound), "ADR"]

    print("\n" + "=" * 60)
    print("3. REGRESSION TARGET (ADR)")
    print("=" * 60)
    print(f"Raw ADR    -> max: {df['ADR'].max():.2f}, skewness: {df['ADR'].skew():.2f}")
    print(f"IQR Upper  -> {upper_bound:.2f} (drops {(df['ADR'] > upper_bound).sum():,} rows)")
    print(f"Clean ADR  -> max: {adr_clean.max():.2f}, skewness: {adr_clean.skew():.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    sns.boxplot(x=df["ADR"], color="#C44E52", ax=axes[0])
    axes[0].set_title("ADR Before IQR Cleaning (Extreme 5400 Outlier)")
    axes[0].set_xlabel("Average Daily Rate (ADR)")

    sns.histplot(adr_clean, bins=40, kde=True, color="#55A868", ax=axes[1])
    axes[1].set_title(f"ADR After IQR Cleaning (≤ {upper_bound:.0f})")
    axes[1].set_xlabel("Average Daily Rate (ADR)")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_target_adr_distribution.png", dpi=200)
    plt.close()


def plot_cancellation_by_categories(df: pd.DataFrame) -> None:
    if "IsCanceled" not in df.columns:
        return

    cat_features = [c for c in ["DepositType", "MarketSegment", "CustomerType", "DistributionChannel"] if c in df.columns]
    if not cat_features:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_features):
        rates = (
            df.groupby(col, observed=False)["IsCanceled"]
            .mean()
            .sort_values(ascending=False) * 100
        )
        sns.barplot(x=rates.values, y=rates.index, color="#C44E52", ax=ax)
        ax.set_title(f"Cancellation Rate by {col}")
        ax.set_xlabel("Cancellation Rate (%)")
        ax.set_ylabel("")
        ax.set_xlim(0, 116)
        for i, val in enumerate(rates.values):
            ax.text(val + 1, i, f"{val:.1f}%", va="center", fontsize=9)

    for ax in axes[len(cat_features):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_cancellation_by_categories.png", dpi=200)
    plt.close()


def plot_numeric_vs_cancellation(df: pd.DataFrame) -> None:
    if "IsCanceled" not in df.columns:
        return

    # Cap extreme ADR outlier for readable visualization only
    q1, q3 = df["ADR"].quantile(0.25), df["ADR"].quantile(0.75)
    adr_upper = q3 + 1.5 * (q3 - q1)
    df_plot = df.copy()
    df_plot.loc[df_plot["ADR"] > adr_upper, "ADR"] = np.nan

    num_features = [c for c in ["LeadTime", "ADR", "TotalOfSpecialRequests", "TotalNights"] if c in df_plot.columns]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for ax, col in zip(axes, num_features):
        sns.boxplot(data=df_plot, x="IsCanceled", y=col, hue="IsCanceled", legend=False, ax=ax)
        ax.set_title(f"{col} vs IsCanceled" + (" (IQR-Capped)" if col == "ADR" else ""))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Not Canceled (0)", "Canceled (1)"])
        ax.set_xlabel("")

    for ax in axes[len(num_features):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_numeric_vs_cancellation.png", dpi=200)
    plt.close()


def plot_correlations(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr()

    print("\n" + "=" * 60)
    print("4. TOP CORRELATIONS")
    print("=" * 60)
    if "IsCanceled" in corr.columns:
        print("\nTop correlations with IsCanceled:")
        print(corr["IsCanceled"].drop("IsCanceled").sort_values(key=abs, ascending=False).head(10).round(3))

    if "ADR" in corr.columns:
        print("\nTop correlations with ADR:")
        print(corr["ADR"].drop("ADR").sort_values(key=abs, ascending=False).head(10).round(3))

    # Plot heatmap of top 15 most relevant numeric features
    selected = list(dict.fromkeys(
        (corr["IsCanceled"].abs().sort_values(ascending=False).head(10).index.tolist() if "IsCanceled" in corr.columns else [])
        + (corr["ADR"].abs().sort_values(ascending=False).head(8).index.tolist() if "ADR" in corr.columns else [])
    ))[:15]

    if len(selected) >= 2:
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(
            corr.loc[selected, selected],
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            square=True,
            ax=ax,
        )
        ax.set_title("Correlation Heatmap (Top Numeric Features)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=200)
        plt.close()


def check_potential_leakage(df: pd.DataFrame) -> None:
    suspects = [c for c in ["ReservationStatus", "ReservationStatusDate", "AssignedRoomType"] if c in df.columns]
    print("\n" + "=" * 60)
    print("5. LEAKAGE CHECK")
    print("=" * 60)
    if suspects:
        print(f"WARNING - Post-booking columns still in dataframe: {suspects}")
        print("Exclude these from Classification/Regression feature lists.")
    else:
        print("Clean: No common post-booking leakage columns detected.")


def run_eda() -> None:
    df_clean = load_and_clean_base()
    df_feat = add_base_features(df_clean)

    print_overview(df_feat)
    plot_classification_target(df_feat)
    plot_regression_target(df_feat)
    plot_cancellation_by_categories(df_feat)
    plot_numeric_vs_cancellation(df_feat)
    plot_correlations(df_feat)
    check_potential_leakage(df_feat)

    print(f"\nEDA complete. All plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_eda()