"""XGBoost Regressor: baseline + tuning."""
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBRegressor

from src.regression.reg_common import SEED, get_split, make_pipeline, run_experiment

NAME = "XGBoost"

# Search space (optimization metric: RMSE)
PARAM_DIST = {
    "model__regressor__n_estimators": randint(200, 700),
    "model__regressor__learning_rate": loguniform(0.02, 0.3),
    "model__regressor__max_depth": randint(3, 10),
    "model__regressor__min_child_weight": randint(1, 10),
    "model__regressor__subsample": uniform(0.6, 0.4),
    "model__regressor__colsample_bytree": uniform(0.6, 0.4),
    "model__regressor__reg_lambda": loguniform(0.1, 10),
}


def build_model(**params):
    defaults = dict(n_estimators=300, learning_rate=0.1, n_jobs=-1, random_state=SEED)
    return make_pipeline(XGBRegressor(**{**defaults, **params}))


def run(X_train, y_train, n_iter=30):
    return run_experiment(NAME, build_model(), build_model(), PARAM_DIST,
                          X_train, y_train, n_iter=n_iter)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    run(X_train, y_train)