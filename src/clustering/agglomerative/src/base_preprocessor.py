"""Data loading and preprocessing for the H2 clustering task (unsupervised only)."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(__file__).resolve().parents[4] / "data" / "H2.csv"

# ---------------------------------------------------------------------------
# Columns that must NOT be used for clustering (leakage audit)
# ---------------------------------------------------------------------------
# Outcome of the booking (direct leakage).
DIRECT_LEAKAGE_COLS = ["IsCanceled", "ReservationStatus", "ReservationStatusDate"]

# Only known / still changing after the booking was made.
POST_BOOKING_COLS = ["AssignedRoomType", "BookingChanges", "DaysInWaitingList"]

# Month name -> number (for the cyclical month encoding).
MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}

# ---------------------------------------------------------------------------
# Clustering feature lists
# ---------------------------------------------------------------------------
# Not used (besides the leakage columns above):
#   Agent, Company, Country                     -> IDs / very high cardinality
#   StaysInWeekendNights, StaysInWeekNights     -> merged into TotalNights
#   Adults, Children, Babies                    -> merged into TotalGuests
#   PreviousCancellations/PreviousBookingsNotCanceled -> merged into PrevCancelRatio
#   DistributionChannel                         -> redundant with MarketSegment
#   ReservedRoomType                            -> room code, little segmentation value
#   ArrivalDateYear / WeekNumber / DayOfMonth   -> month (sin/cos) is enough
#   IsRepeatedGuest, PrevCancelRatio, RequiredCarParkingSpaces
#       -> ~98% zeros. After StandardScaler a "1" becomes ~+4 to +7 SD, so these
#          flags dominate the Euclidean distance and the first run produced one
#          tiny cluster per flag (~2% each). They are used for PROFILING only.
CLUST_NUM_FEATURES = [
    "LeadTime", "ADR", "TotalNights", "TotalGuests",
    "TotalOfSpecialRequests", "ArrivalMonthSin", "ArrivalMonthCos",
]

# Rare flags kept out of the distance computation but shown in cluster profiles.
CLUST_PROFILE_ONLY_FEATURES = [
    "IsRepeatedGuest", "PrevCancelRatio", "RequiredCarParkingSpaces",
]
CLUST_CAT_FEATURES = ["MarketSegment", "CustomerType", "DepositType", "Meal"]

# Right-skewed features -> log1p before scaling.
CLUST_LOG_FEATURES = ["LeadTime", "TotalNights"]

# ---------------------------------------------------------------------------
# Loading & cleaning
# ---------------------------------------------------------------------------
def adr_iqr_bounds(adr: pd.Series) -> tuple[float, float]:
    """IQR bounds used for ADR outlier removal (shared by the loader and the EDA)."""
    q1, q3 = adr.quantile(0.25), adr.quantile(0.75)
    iqr = q3 - q1
    return max(0.0, q1 - 1.5 * iqr), q3 + 1.5 * iqr


def load_and_clean_base(
    data_path: Path = DATA_PATH,
    drop_duplicates: bool = False,
    remove_extreme_adr: bool = False,
) -> pd.DataFrame:
    """Load H2.csv and apply the basic cleaning (rows are removed, columns are kept)."""
    df = pd.read_csv(data_path)

    # Strip whitespace in text columns.
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # "Undefined" is a placeholder for a missing category -> NaN (imputed later).
    if "MarketSegment" in df.columns:
        df["MarketSegment"] = df["MarketSegment"].replace("Undefined", np.nan)

    # Remove invalid bookings with zero guests.
    total_guests = (
        df["Adults"].fillna(0) + df["Children"].fillna(0) + df["Babies"].fillna(0)
    )
    df = df[total_guests > 0].copy()

    # Optional: IQR-based removal of extreme ADR values.
    if remove_extreme_adr:
        lower, upper = adr_iqr_bounds(df["ADR"])
        df = df[(df["ADR"] >= lower) & (df["ADR"] <= upper)].copy()

    # Optional: drop exact duplicate rows.
    if drop_duplicates:
        df = df.drop_duplicates().copy()

    return df.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Feature engineering (row-wise only)
# ---------------------------------------------------------------------------
def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that use only information from the same row."""
    df = df.copy()

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = (
    df["Adults"].fillna(0)
    + df["Children"].fillna(0)
    + df["Babies"].fillna(0)
)
    # Cyclical month encoding so December and January are close together.
    month_num = df["ArrivalDateMonth"].map(MONTH_MAP)
    df["ArrivalMonthSin"] = np.sin(2 * np.pi * month_num / 12)
    df["ArrivalMonthCos"] = np.cos(2 * np.pi * month_num / 12)

    # Share of previous bookings that were canceled by the guest.
    prev_total = df["PreviousCancellations"] + df["PreviousBookingsNotCanceled"]
    df["PrevCancelRatio"] = np.where(
        prev_total > 0, df["PreviousCancellations"] / prev_total, 0.0
    )

    return df

# ---------------------------------------------------------------------------
# Clustering data + preprocessing
# ---------------------------------------------------------------------------
def load_clustering_data(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Single entry point for the data used by ALL clustering algorithms.

    - extreme ADR outliers removed (Ward / K-Means / GMM are outlier-sensitive)
    - bookings with 0 nights removed (invalid stays)
    - duplicates kept (identical bookings are legitimate demand)
    """
    df = load_and_clean_base(
        data_path=data_path, drop_duplicates=False, remove_extreme_adr=True
    )
    df = add_base_features(df)
    df = df[df["TotalNights"] > 0].reset_index(drop=True)
    return df

def build_clustering_preprocessor() -> ColumnTransformer:
    """Preprocessing for distance-based clustering.

    - skewed numerics : median impute -> log1p -> StandardScaler
    - other numerics  : median impute -> StandardScaler
    - categoricals    : constant impute -> one-hot (rare categories grouped)
    Output is fully numeric and NaN-free, so Euclidean distance is valid.
    """
    log_feats = CLUST_LOG_FEATURES
    plain_feats = [c for c in CLUST_NUM_FEATURES if c not in log_feats]

    log_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    plain_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=0.01,
            max_categories=20,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("log", log_pipe, log_feats),
            ("num", plain_pipe, plain_feats),
            ("cat", cat_pipe, CLUST_CAT_FEATURES),
        ],
        remainder="drop",
    )

# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df_clust = load_clustering_data()
    pre = build_clustering_preprocessor()
    X = pre.fit_transform(df_clust)

    print("Clustering data shape :", df_clust.shape)
    print("Feature matrix shape  :", X.shape)
    print("Any NaN left?         :", np.isnan(X).any())
    print("Any inf left?         :", np.isinf(X).any())