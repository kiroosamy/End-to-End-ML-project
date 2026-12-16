"""EDA for the H2 clustering task."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no GUI needed, we only save figures
import matplotlib.pyplot as plt
import seaborn as sns

from base_preprocessor import (
    DATA_PATH,
    DIRECT_LEAKAGE_COLS,
    POST_BOOKING_COLS,
    CLUST_NUM_FEATURES,
    CLUST_CAT_FEATURES,
    CLUST_LOG_FEATURES,
    adr_iqr_bounds,
    load_and_clean_base,
    load_clustering_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def _grid(n: int, ncols: int = 4):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).flatten()
    return fig, axes


# ---------------------------------------------------------------------------
# 1. Raw data quality
# ---------------------------------------------------------------------------
def print_raw_quality() -> None:
    raw = pd.read_csv(DATA_PATH)
    print("=" * 60)
    print("1. RAW DATA QUALITY")
    print("=" * 60)
    print(f"Raw shape: {raw.shape}  (expected 79330 x 31)")
    print(f"Duplicate rows: {raw.duplicated().sum():,}")

    missing = raw.isna().sum()
    print("\nMissing values (NaN):")
    print(missing[missing > 0] if (missing > 0).any() else "  none")

    # Justifies excluding Agent / Company / Country from clustering.
    for col in ["Agent", "Company"]:
        n_null = (raw[col].astype(str).str.strip() == "NULL").sum()
        print(f"'NULL' in {col}: {n_null:,} ({n_null / len(raw) * 100:.1f}%), "
              f"{raw[col].nunique()} unique values")
    print(f"Country: {raw['Country'].nunique()} unique values")

    n_und = (raw["MarketSegment"].astype(str).str.strip() == "Undefined").sum()
    print(f"'Undefined' in MarketSegment: {n_und:,}")

    zero_guests = (raw["Adults"].fillna(0) + raw["Children"].fillna(0) + raw["Babies"].fillna(0) == 0).sum()
    zero_nights = (raw["StaysInWeekendNights"] + raw["StaysInWeekNights"] == 0).sum()
    print(f"Bookings with 0 guests: {zero_guests:,}")
    print(f"Bookings with 0 nights: {zero_nights:,}")


# ---------------------------------------------------------------------------
# 2. ADR outliers (justifies the cleaning rule used for clustering)
# ---------------------------------------------------------------------------
def plot_adr_outliers() -> None:
    df = load_and_clean_base()  # only zero-guest rows removed
    lower, upper = adr_iqr_bounds(df["ADR"])
    n_high = int((df["ADR"] > upper).sum())
    n_low = int((df["ADR"] < lower).sum())
    adr_clean = df.loc[(df["ADR"] >= lower) & (df["ADR"] <= upper), "ADR"]

    print("\n" + "=" * 60)
    print("2. ADR OUTLIERS")
    print("=" * 60)
    print(f"Raw ADR   -> min: {df['ADR'].min():.2f}, max: {df['ADR'].max():.2f}, skew: {df['ADR'].skew():.2f}")
    print(f"IQR bounds -> [{lower:.2f}, {upper:.2f}]")
    print(f"Rows above upper bound: {n_high:,}")
    print(f"Rows below lower bound (incl. free stays with ADR=0): {n_low:,}")
    print(f"Clean ADR -> max: {adr_clean.max():.2f}, skew: {adr_clean.skew():.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.boxplot(x=df["ADR"], color="#C44E52", ax=axes[0])
    axes[0].set_title("ADR Before IQR Cleaning")
    axes[0].set_xlabel("Average Daily Rate (ADR)")
    sns.histplot(adr_clean, bins=40, kde=True, color="#55A868", ax=axes[1])
    axes[1].set_title(f"ADR After IQR Cleaning ({lower:.0f} to {upper:.0f})")
    axes[1].set_xlabel("Average Daily Rate (ADR)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_adr_outliers.png", dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# 3. Clustering EDA
# ---------------------------------------------------------------------------
def plot_clustering_eda(df_clust: pd.DataFrame) -> None:
    """EDA on exactly the data and features the clustering models will see."""
    print("\n" + "=" * 60)
    print("3. CLUSTERING EDA")
    print("=" * 60)
    print(f"Clustering data shape: {df_clust.shape}")
    print(f"Numeric features    ({len(CLUST_NUM_FEATURES)}): {CLUST_NUM_FEATURES}")
    print(f"Categorical features({len(CLUST_CAT_FEATURES)}): {CLUST_CAT_FEATURES}")

    feats = CLUST_NUM_FEATURES + CLUST_CAT_FEATURES
    missing = df_clust[feats].isna().sum()
    print("\nMissing values in clustering features:")
    print(missing[missing > 0] if (missing > 0).any() else "  none")
    print(f"Duplicate rows on clustering features (kept): {df_clust[feats].duplicated().sum():,}")

    print("\n--- Numeric summary ---")
    print(df_clust[CLUST_NUM_FEATURES].describe().round(2).T)

    # Skewness before / after log1p -> justifies CLUST_LOG_FEATURES
    skew = pd.DataFrame({"raw_skew": df_clust[CLUST_NUM_FEATURES].skew()})
    skew["log1p_skew"] = np.nan
    for c in CLUST_LOG_FEATURES:
        skew.loc[c, "log1p_skew"] = np.log1p(df_clust[c]).skew()
    print(f"\n--- Skewness (log1p applied to: {CLUST_LOG_FEATURES}) ---")
    print(skew.round(2))

    print("\n--- Categorical distributions (%) ---")
    for col in CLUST_CAT_FEATURES:
        print(f"\n{col}:")
        print((df_clust[col].value_counts(normalize=True, dropna=False) * 100).round(2))

    # (a) numeric distributions
    fig, axes = _grid(len(CLUST_NUM_FEATURES))
    for ax, col in zip(axes, CLUST_NUM_FEATURES):
        sns.histplot(df_clust[col], bins=40, color="#4C72B0", ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
    for ax in axes[len(CLUST_NUM_FEATURES):]:
        ax.axis("off")
    fig.suptitle("Clustering Features - Numeric Distributions", y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_clust_numeric_distributions.png", dpi=200, bbox_inches="tight")
    plt.close()

    # (b) before / after log1p for skewed features
    fig, axes = plt.subplots(len(CLUST_LOG_FEATURES), 2,
                             figsize=(10, 3.6 * len(CLUST_LOG_FEATURES)))
    axes = np.atleast_2d(axes)
    for i, col in enumerate(CLUST_LOG_FEATURES):
        sns.histplot(df_clust[col], bins=40, color="#C44E52", ax=axes[i, 0])
        axes[i, 0].set_title(f"{col} (raw, skew={df_clust[col].skew():.2f})")
        sns.histplot(np.log1p(df_clust[col]), bins=40, color="#55A868", ax=axes[i, 1])
        axes[i, 1].set_title(f"log1p({col}) (skew={np.log1p(df_clust[col]).skew():.2f})")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_clust_log_transform.png", dpi=200)
    plt.close()

    # (c) outliers (box plots)
    fig, axes = _grid(len(CLUST_NUM_FEATURES))
    for ax, col in zip(axes, CLUST_NUM_FEATURES):
        sns.boxplot(x=df_clust[col], color="#8172B3", ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
    for ax in axes[len(CLUST_NUM_FEATURES):]:
        ax.axis("off")
    fig.suptitle("Clustering Features - Outlier Check", y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_clust_outliers.png", dpi=200, bbox_inches="tight")
    plt.close()

    # (d) categorical distributions
    fig, axes = _grid(len(CLUST_CAT_FEATURES), ncols=2)
    for ax, col in zip(axes, CLUST_CAT_FEATURES):
        pct = df_clust[col].value_counts(normalize=True, dropna=False) * 100
        sns.barplot(x=pct.values, y=pct.index.astype(str), color="#4C72B0", ax=ax)
        ax.set_title(col)
        ax.set_xlabel("% of bookings")
        ax.set_ylabel("")
    for ax in axes[len(CLUST_CAT_FEATURES):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_clust_categorical.png", dpi=200)
    plt.close()

    # (e) correlation between clustering features
    corr = df_clust[CLUST_NUM_FEATURES].corr()
    print("\n--- Highly correlated pairs (|r| > 0.6) ---")
    pairs = [
        (a, b, round(corr.loc[a, b], 2))
        for i, a in enumerate(corr.columns)
        for b in corr.columns[i + 1:]
        if abs(corr.loc[a, b]) > 0.6
    ]
    print(pairs if pairs else "  none")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Clustering Features - Correlation")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_clust_correlation.png", dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# 4. Leakage check
# ---------------------------------------------------------------------------
def check_potential_leakage() -> None:
    banned = set(DIRECT_LEAKAGE_COLS + POST_BOOKING_COLS)
    feats = set(CLUST_NUM_FEATURES + CLUST_CAT_FEATURES)
    bad = sorted(banned & feats)

    print("\n" + "=" * 60)
    print("4. LEAKAGE CHECK (clustering feature list vs. outcome / post-booking columns)")
    print("=" * 60)
    if bad:
        print(f"  [WARNING] leakage-prone features in clustering list -> {bad}")
    else:
        print("  [OK] Clustering features are clean (no outcome or post-booking columns).")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run_eda() -> None:
    print_raw_quality()
    plot_adr_outliers()
    plot_clustering_eda(load_clustering_data())
    check_potential_leakage()
    print(f"\nEDA complete. All plots saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_eda()
