"""
K-Nearest Neighbors Regressor: baseline + tuning.
Run from the project root: python -m src.regression.knn_reg.reg_knn
KNN is distance-based, so it relies on the shared preprocessor scaling the numeric features.
"""
from scipy.stats import randint
from sklearn.neighbors import KNeighborsRegressor

from src.regression.reg_common import get_split, make_pipeline, run_experiment

NAME = "KNN"

# Search space (optimization metric: RMSE)
PARAM_DIST = {
    "model__regressor__n_neighbors": randint(3, 40),
    "model__regressor__weights": ["uniform", "distance"],
    "model__regressor__p": [1, 2],            # 1 = Manhattan, 2 = Euclidean distance
}


def build_model(**params):
    defaults = dict(n_neighbors=5, n_jobs=-1)
    return make_pipeline(KNeighborsRegressor(**{**defaults, **params}))


def run(X_train, y_train, n_iter=20):
    return run_experiment(NAME, build_model(), build_model(), PARAM_DIST,
                          X_train, y_train, n_iter=n_iter)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    run(X_train, y_train)
