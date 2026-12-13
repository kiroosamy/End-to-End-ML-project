"""Runs the 3 tuned regression models, compares them with the baselines on the test set,
and saves the best one to src/regression/best_regression_model.pkl.

Run from the project root:  python src/regression/train_tuned.py
"""
import joblib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in [ROOT / "src", ROOT / "Linear_Reg", ROOT / "RF_Reg", ROOT / "XGBoost_Reg"]:
    sys.path.insert(0, str(p))

import pandas as pd

import reg_linear
import reg_linear_tuned
import reg_random_forest
import reg_random_forest_tuned
import reg_xgboost
import reg_xgboost_tuned
from reg_common import get_split
from reg_tuning import BEST_MODEL_PATH, evaluate


def main():
    data = get_split()
    X_train, X_test, y_train, y_test = data
    print(f"train: {X_train.shape} | test: {X_test.shape}\n")

    # baselines (Youssef's models with default params) -> only for comparison, not saved
    baselines = []
    for module in [reg_linear, reg_random_forest, reg_xgboost]:
        model = module.build_model().fit(X_train, y_train)
        baselines.append({"name": module.NAME + "_baseline", **evaluate(module.NAME, model, X_test, y_test)})
    print()

    # tuned models -> each one is saved and logged in src/model_runs.csv
    tuned = []
    for module in [reg_linear_tuned, reg_random_forest_tuned, reg_xgboost_tuned]:
        tuned.append(module.run(data))
        print()

    summary = pd.DataFrame(baselines + [{k: r[k] for k in ["name", "rmse", "mae", "r2"]} for r in tuned])
    print(summary.sort_values("rmse").to_string(index=False))

    best = min(tuned, key=lambda r: r["rmse"])
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # compressed so the file stays small enough for the repo (load it normally with joblib.load)
    joblib.dump(best["model"], BEST_MODEL_PATH, compress=("lzma", 9))
    print(f"\nBest model: {best['name']} (RMSE = {best['rmse']}, R2 = {best['r2']}) -> {BEST_MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
