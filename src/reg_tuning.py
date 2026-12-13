"""Shared helpers for the tuned regression models (hyperparameter tuning, test evaluation, saving, logging)."""
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV

from reg_common import SEED, make_pipeline

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
REGRESSION_DIR = SRC_DIR / "regression"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "regression"     # every tuned model (gitignored)
BEST_MODEL_PATH = REGRESSION_DIR / "best_regression_model.pkl"
RUNS_CSV = SRC_DIR / "model_runs.csv"
RUNS_COLUMNS = ["task", "model_name", "r2", "rmse", "params", "model_path"]

# the model sits inside TransformedTargetRegressor (log target), so its params live under this prefix
PARAM_PREFIX = "model__regressor__"


def tune(name, estimator, param_dist, X_train, y_train, n_iter=20, n_jobs=-1):
    """RandomizedSearchCV with 5-fold CV on the training set only, scored by RMSE."""
    search = RandomizedSearchCV(
        make_pipeline(estimator),
        param_distributions={PARAM_PREFIX + k: v for k, v in param_dist.items()},
        n_iter=n_iter,
        scoring="neg_root_mean_squared_error",
        cv=KFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=n_jobs,
        random_state=SEED,
        refit=True,
    )
    t0 = time.time()
    search.fit(X_train, y_train)
    best_params = {k.replace(PARAM_PREFIX, ""): _to_builtin(v) for k, v in search.best_params_.items()}
    print(f"[{name}] tuned in {time.time() - t0:.0f}s | CV RMSE = {-search.best_score_:.3f}")
    print(f"[{name}] best params: {best_params}")
    return search.best_estimator_, best_params, -search.best_score_


def evaluate(name, model, X_test, y_test):
    """Final scores on the held-out 20% test set."""
    pred = model.predict(X_test)
    scores = {
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
        "mae": round(float(mean_absolute_error(y_test, pred)), 3),
        "r2": round(float(r2_score(y_test, pred)), 4),
    }
    print(f"[{name}] TEST -> RMSE = {scores['rmse']} | MAE = {scores['mae']} | R2 = {scores['r2']}")
    return scores


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def log_run(model_name, r2, rmse, params, model_path, task="regression"):
    """Append one row to src/model_runs.csv (creates the file with a header if it doesn't exist)."""
    is_new = not RUNS_CSV.exists()
    try:
        rel_path = Path(model_path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        rel_path = str(model_path)
    with open(RUNS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "task": task,
            "model_name": model_name,
            "r2": r2,
            "rmse": rmse,
            "params": json.dumps(params),
            "model_path": rel_path,
        })


def run_tuned_model(name, estimator, param_dist, data, n_iter=20, n_jobs=-1):
    """Tune -> evaluate on test -> save -> log. Returns everything the runner needs."""
    X_train, X_test, y_train, y_test = data
    model, params, cv_rmse = tune(name, estimator, param_dist, X_train, y_train, n_iter, n_jobs)
    scores = evaluate(name, model, X_test, y_test)
    path = save_model(model, MODELS_DIR / f"{name}.pkl")
    log_run(name, scores["r2"], scores["rmse"], params, path)
    return {"name": name, "model": model, "params": params, "cv_rmse": round(cv_rmse, 3), **scores}


def _to_builtin(v):
    """numpy numbers -> plain python so the params can be written as JSON."""
    if isinstance(v, np.generic):
        return v.item()
    return v
