from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pathlib import Path

# for github 
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "H2.csv"

# delw ana basheel ay ma3loma el model msh el mafrood ye3rfa zy low el hagez et8yar aw rakam el 2oda
DIRECT_LEAKAGE_COLS = ["ReservationStatus", "ReservationStatusDate"]

POST_BOOKING_COLS = ["AssignedRoomType", "BookingChanges", "DaysInWaitingList"]

# hena ana ba7wel el timeline mn linear ly darya 34an yefham en dec wara jan wy hakaza
MONTH_MAP = {
    "January": 1, "February": 2, "March": 3, "April": 4,
    "May": 5, "June": 6, "July": 7, "August": 8,
    "September": 9, "October": 10, "November": 11, "December": 12,
}


# hnaa ana bazabt el data ly kol column wy ba3rfo el null wy low fy ma3loma fadya
def load_and_clean_base(
    data_path: Path = DATA_PATH,
    drop_duplicates: bool = False,
    remove_extreme_adr: bool = False,
) -> pd.DataFrame:
    """tamam delw ana nafdaft el data mn el a5ta2 wy mn ay tasreeb"""
    df = pd.read_csv(data_path)
 
    # basheel el masfat el fadya
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in obj_cols:
        df[col] = df[col].str.strip()

    # hena bafhmo en el data text wy low fy haga msh mawgoda keda hya by null
    for col, fill_label in [("Agent", "No_Agent"), ("Company", "No_Company")]:
        if col in df.columns:
            df[col] = (
                df[col]
                .replace("NULL", fill_label)
                .fillna(fill_label)
                .astype(str)
            )

    # hena ba7wel kelmet undeifined ly kema fadya 34an el model mayt3mlesh
    for col in ["MarketSegment", "DistributionChannel"]:
        if col in df.columns:
            df[col] = df[col].replace("Undefined", np.nan)

    # hena bat3mel ma3 a5ta2 el system zy low fy hagez 3adad el nozal2 fy zero
    total_guests = (
        df["Adults"].fillna(0)
        + df["Children"].fillna(0)
        + df["Babies"].fillna(0)
    )
    df = df[total_guests > 0].copy()

    # basheel ay kema shaza fy el dataset
    if remove_extreme_adr and "ADR" in df.columns:
        q1 = df["ADR"].quantile(0.25)
        q3 = df["ADR"].quantile(0.75)
        iqr = q3 - q1

        lower_bound = max(0, q1 - (1.5 * iqr))
        upper_bound = q3 + (1.5 * iqr)

        df = df[(df["ADR"] >= lower_bound) & (df["ADR"] <= upper_bound)].copy()

    # da haga optional 34an low fy hogozat gam3ya el model mayftkrhash duplicates
    if drop_duplicates:
        df = df.drop_duplicates().copy()

    return df.reset_index(drop=True)


# hena ana ba3mel feature engineering
def add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """ hena bazowad features gededa ma7soob mn el column nafso 34an 2odam low et8yar el dataset """
    df = df.copy()

    # 3adad el nozla wy el leyaly
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"].fillna(0) + df["Babies"]

    # hena bashoof low el hagez sharkat aw agent
    df["HasAgent"] = (df["Agent"] != "No_Agent").astype(int)
    df["HasCompany"] = (df["Company"] != "No_Company").astype(int)

    # hena ba bastfeed mn hewar el month ly arkam fa yefham en jan wy dec wara ba3d
    month_num = df["ArrivalDateMonth"].map(MONTH_MAP)
    df["ArrivalMonthSin"] = np.sin(2 * np.pi * month_num / 12)
    df["ArrivalMonthCos"] = np.cos(2 * np.pi * month_num / 12)

    # bashoof nesbet el8a2 el 3amel el sabaka 
    prev_total = df["PreviousCancellations"] + df["PreviousBookingsNotCanceled"]
    df["PrevCancelRatio"] = np.where(
        prev_total > 0, df["PreviousCancellations"] / prev_total, 0.0
    )

    return df


# delw ana 3ayez yet3lem el dataset fa low da5al dataset gededa 3ayezo yefhma wy yetla3 el statistics bet3tha wy keda yekon el pipeline hena genaral
def build_preprocessor(
    num_features: list[str],
    cat_features: list[str],
    scale_numeric: bool = True,
    max_categories: int = 20,
    min_frequency: float = 0.01,
) -> ColumnTransformer:
    """column trasformer """
    #34an kolena yekon 3andena nafs el base wy my7slash leakage 

    # hena ba3lem el  keyam el mo5tlfa 
    num_steps = [("imputer", SimpleImputer(strategy="median"))]

    # hena baw7ad mekyas el arkam lel models (KNN, SVM, PCA aw clustering)
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    
    num_pipeline = Pipeline(steps=num_steps)

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            # تحويل النصوص لأرقام بطريقة تمنع الكراش والـ Overfitting على داتا المناقشة
            (
                "encoder",
                OneHotEncoder(
                    # hena low zhar ay kema gededa momken te3mel error ye3mlha ignore 
                    handle_unknown="ignore",
                    # hena ba7wel a8ly el model myrkez awii 3ala ay namat infrequent 
                    min_frequency=min_frequency,
                    # hena ana 3ayzo ba7d aksa yekoon 20 3amood fa yerkez bas 3ala el hagat el mohema wy yekoon more general
                    max_categories=max_categories,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_features),
            ("cat", cat_pipeline, cat_features),
        ],
        remainder="drop",
    )

# hena basheel ay post booking leakage (da 3refto mn el EDA)
# wy da byhsal 3ala hassab kol model

# 1. Classification (Target: "IsCanceled") 
CLF_NUM_FEATURES = [
    "LeadTime", "ADR", "TotalNights", "StaysInWeekendNights",
    "TotalGuests", "Children", "Babies", "IsRepeatedGuest",
    "PrevCancelRatio", "PreviousBookingsNotCanceled", "BookingChanges",
    "DaysInWaitingList", "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "HasAgent", "HasCompany", "ArrivalMonthSin", "ArrivalMonthCos",
    "ArrivalDateYear",
]
CLF_CAT_FEATURES = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType", "Agent",
]

# 2. Regression (Target: "ADR") -> enable IQR outlier removal + exclude IsCanceled
REG_NUM_FEATURES = [
    "LeadTime", "TotalNights", "StaysInWeekendNights",
    "TotalGuests", "Children", "Babies",
    "IsRepeatedGuest", "PrevCancelRatio", "BookingChanges",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
    "HasAgent", "HasCompany", "ArrivalMonthSin", "ArrivalMonthCos",
    "ArrivalDateYear",
]
REG_CAT_FEATURES = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType",
]

# 3. Clustering (Unsupervised) -> enable IQR outlier removal, compact categories
CLUST_NUM_FEATURES = [
    "LeadTime", "ADR", "TotalNights", "StaysInWeekendNights",
    "TotalGuests", "Children", "TotalOfSpecialRequests",
    "IsRepeatedGuest", "PrevCancelRatio", "BookingChanges",
    "RequiredCarParkingSpaces", "ArrivalMonthSin", "ArrivalMonthCos",
]
CLUST_CAT_FEATURES = [
    "MarketSegment", "CustomerType", "DepositType", "Meal",
]

# test lel file
if __name__ == "__main__":
    df_clean = load_and_clean_base()
    df_feat = add_base_features(df_clean)

    sample_num = [
        "LeadTime", "TotalNights", "TotalGuests",
        "PrevCancelRatio", "ArrivalMonthSin", "ArrivalMonthCos",
    ]
    sample_cat = [
        "Meal", "Country", "MarketSegment",
        "DistributionChannel", "DepositType", "CustomerType",
    ]

    preprocessor = build_preprocessor(sample_num, sample_cat)
    X_sample = preprocessor.fit_transform(df_feat)

    print("Data shape after cleaning:", df_feat.shape)
    print("X shape after pipeline:", X_sample.shape)
    print("Any NaN values left?:", np.isnan(X_sample).any())