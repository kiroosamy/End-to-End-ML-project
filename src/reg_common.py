import time

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from base_preprocessor import add_base_features, build_preprocessor, load_and_clean_base

SEED = 42
TARGET = "ADR"

# Prediction point: the moment the booking is made.
# Excluded on purpose: BookingChanges, RequiredCarParkingSpaces, TotalOfSpecialRequests
# (they accumulate after booking), plus IsCanceled / ReservationStatus* / AssignedRoomType.
REG_NUM = [
    "LeadTime", "TotalNights", "StaysInWeekendNights", "TotalGuests",
    "Children", "Babies", "IsRepeatedGuest", "PrevCancelRatio",
    "HasAgent", "HasCompany", "ArrivalMonthSin", "ArrivalMonthCos",
    "ArrivalDateYear",
]
REG_CAT = [
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "CustomerType",
]


def load_regression_data() -> pd.DataFrame:
    df = load_and_clean_base(drop_duplicates=True)       # dedup BEFORE splitting
    df = add_base_features(df)
    df = df[df["TotalNights"] > 0]                        # no real rate without nights
    df = df[(df[TARGET] > 0) & (df[TARGET] < 1000)]       # free stays + 5400 entry error
    return df.reset_index(drop=True)


def get_split():
    """Fixed 80/20 split"""
    df = load_regression_data()
    X, y = df[REG_NUM + REG_CAT], df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=SEED)


def make_pipeline(estimator, log_target: bool = True) -> Pipeline:
    """Preprocessing + model in one object, so scaling/encoding is fitted on train folds only."""
    model = (TransformedTargetRegressor(regressor=estimator, func=np.log1p,
                                        inverse_func=np.expm1)
             if log_target else estimator)
    return Pipeline([("prep", build_preprocessor(REG_NUM, REG_CAT)), ("model", model)])


def cv_evaluate(name: str, pipeline: Pipeline, X_train, y_train, n_splits: int = 5) -> dict:
    """5-fold CV on the training set only (no test data used)."""
    # Cross-validation reduces that split-dependence fa every data point gets used for both training and validation
    # fa han2alel el overfitting w better use of the data
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    scoring = {"MAE": "neg_mean_absolute_error",
               "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
    t0 = time.time()
    res = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    out = {
        "model": name,
        "CV_MAE": round(-res["test_MAE"].mean(), 3),
        "CV_RMSE": round(-res["test_RMSE"].mean(), 3),
        "CV_R2": round(res["test_R2"].mean(), 3),
        "time_s": round(time.time() - t0, 1),
    }
    print(out)
    return out