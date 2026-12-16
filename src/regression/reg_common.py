"""
Shared pieces for all regression models (features, data, split, CV evaluation).
Each model lives in its own file and only defines its estimator + (later) its tuning space.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.base_preprocessor import add_base_features, build_preprocessor, load_and_clean_base

SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / "regression"
TUNING_METRIC = "neg_root_mean_squared_error"   # optimization metric (RMSE)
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
    """Fixed 80/20 split. The test part must stay untouched until the final evaluation."""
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
    #5-fold CV on the training set only (no test data used)
    #we use 4/5 for train and 1 for testing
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


def _describe(dist):
    """Readable form of a search-space entry (list or scipy distribution)."""
    if isinstance(dist, list):
        return dist
    return f"{dist.dist.name}{dist.args}{dist.kwds or ''}"


def tune(name: str, pipeline: Pipeline, param_dist: dict, X_train, y_train,
         n_iter: int = 20, cv_splits: int = 3) -> RandomizedSearchCV:
    """
    RandomizedSearchCV on the TRAINING set only (test set never used).
    Optimization metric: RMSE. Search space and best config are saved to JSON.
    """
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=n_iter,
                                scoring=TUNING_METRIC, cv=cv, random_state=SEED,
                                n_jobs=1, refit=True, verbose=1)
    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "model": name,
        "optimization_metric": "RMSE",
        "tuning_cv_folds": cv_splits,
        "n_iter": n_iter,
        "search_space": {k: _describe(v) for k, v in param_dist.items()},
        "best_params": {k: (v.item() if hasattr(v, "item") else v)
                        for k, v in search.best_params_.items()},
        "best_tuning_cv_rmse": round(-search.best_score_, 3),
        "tuning_time_s": elapsed,
    }
    (OUTPUT_DIR / f"{name}_best_params.json").write_text(json.dumps(record, indent=2, default=str))
    print(f"[{name}] best RMSE (tuning CV): {record['best_tuning_cv_rmse']} in {elapsed}s")
    return search


def run_experiment(name, baseline_pipe, tuned_pipe, param_dist, X_train, y_train,
                   n_iter: int = 20) -> list:
    """Baseline vs tuned, both scored with the same 5-fold CV on the training set."""
    base = cv_evaluate(f"{name} (baseline)", baseline_pipe, X_train, y_train)
    search = tune(name, tuned_pipe, param_dist, X_train, y_train, n_iter=n_iter)
    best_pipe = clone(tuned_pipe).set_params(**search.best_params_)
    tuned = cv_evaluate(f"{name} (tuned)", best_pipe, X_train, y_train)
    return [base, tuned]
