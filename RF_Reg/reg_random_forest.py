from sklearn.ensemble import RandomForestRegressor

from reg_common import SEED, cv_evaluate, get_split, make_pipeline

NAME = "RandomForest"


def build_model(**params):
    defaults = dict(n_estimators=100, n_jobs=-1, random_state=SEED)
    return make_pipeline(RandomForestRegressor(**{**defaults, **params}))


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    cv_evaluate(NAME, build_model(), X_train, y_train)