"""Random Forest Regressor: baseline + tuning."""
from scipy.stats import randint
from sklearn.ensemble import RandomForestRegressor

from src.regression.reg_common import SEED, get_split, make_pipeline, run_experiment

NAME = "RandomForest"

# Search space (optimization metric: RMSE)
PARAM_DIST = {
    "model__regressor__n_estimators": randint(100, 300),
    "model__regressor__max_depth": [10, 15, 20, 30, None],
    "model__regressor__min_samples_leaf": randint(1, 6),
    "model__regressor__max_features": [0.3, 0.5, 0.7, 1.0],
}


def build_model(**params):
    defaults = dict(n_estimators=100, n_jobs=-1, random_state=SEED)
    return make_pipeline(RandomForestRegressor(**{**defaults, **params}))


def run(X_train, y_train, n_iter=10):
    return run_experiment(NAME, build_model(), build_model(), PARAM_DIST,
                          X_train, y_train, n_iter=n_iter)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    run(X_train, y_train)