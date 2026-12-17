"""
Decision Tree Regressor: baseline + tuning.
Run from the project root: python -m src.regression.dt_reg.reg_decision_tree
The baseline is a fully grown tree (default settings), which overfits;
tuning limits the depth and leaf sizes so the tree generalizes better.
"""
from scipy.stats import randint
from sklearn.tree import DecisionTreeRegressor

from src.regression.reg_common import SEED, get_split, make_pipeline, run_experiment

NAME = "DecisionTree"

# Search space (optimization metric: RMSE)
PARAM_DIST = {
    "model__regressor__max_depth": [5, 10, 15, 20, 25, None],
    "model__regressor__min_samples_split": randint(2, 50),
    "model__regressor__min_samples_leaf": randint(1, 30),
    "model__regressor__max_features": [None, "sqrt", 0.5, 0.7],
}


def build_model(**params):
    defaults = dict(random_state=SEED)
    return make_pipeline(DecisionTreeRegressor(**{**defaults, **params}))


def run(X_train, y_train, n_iter=30):
    return run_experiment(NAME, build_model(), build_model(), PARAM_DIST,
                          X_train, y_train, n_iter=n_iter)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    run(X_train, y_train)
