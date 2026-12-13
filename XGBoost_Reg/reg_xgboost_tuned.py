# XGBoost (tuned)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from xgboost import XGBRegressor

from reg_common import SEED, get_split
from reg_tuning import run_tuned_model

NAME = "XGBoost_tuned"
PARAM_DIST = {
    "n_estimators": [300, 500, 800],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [4, 6, 8, 10],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_lambda": [1, 3, 5],
}
N_ITER = 20


def run(data=None):
    estimator = XGBRegressor(tree_method="hist", n_jobs=-1, random_state=SEED)
    return run_tuned_model(NAME, estimator, PARAM_DIST, data or get_split(), n_iter=N_ITER, n_jobs=1)


if __name__ == "__main__":
    run()
