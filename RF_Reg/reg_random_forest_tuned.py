# Random Forest (tuned)
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.ensemble import RandomForestRegressor

from reg_common import SEED, get_split
from reg_tuning import run_tuned_model

NAME = "RandomForest_tuned"
PARAM_DIST = {
    "n_estimators": [100, 200],
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.3, 0.5],
}
N_ITER = 10


def run(data=None):
    # the trees use all cores, so the search itself runs one fit at a time
    estimator = RandomForestRegressor(n_jobs=-1, random_state=SEED)
    return run_tuned_model(NAME, estimator, PARAM_DIST, data or get_split(), n_iter=N_ITER, n_jobs=1)


if __name__ == "__main__":
    run()
