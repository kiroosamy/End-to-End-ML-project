"""
Linear Regression (baseline) and Ridge (its tunable version). Run: python reg_linear.py
Plain LinearRegression has no hyperparameters, so tuning uses Ridge's regularization strength.
"""
from scipy.stats import loguniform
from sklearn.linear_model import LinearRegression, Ridge

from src.regression.reg_common import SEED, get_split, make_pipeline, run_experiment

NAME = "LinearRegression"

# Search space (optimization metric: RMSE)
PARAM_DIST = {"model__regressor__alpha": loguniform(1e-3, 1e3)}


def build_model():                       # baseline
    return make_pipeline(LinearRegression())


def build_tunable():                     # same pipeline but with Ridge
    return make_pipeline(Ridge(random_state=SEED))


def run(X_train, y_train, n_iter=20):
    return run_experiment(NAME, build_model(), build_tunable(), PARAM_DIST,
                          X_train, y_train, n_iter=n_iter)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    run(X_train, y_train)