from xgboost import XGBRegressor

from reg_common import SEED, cv_evaluate, get_split, make_pipeline

NAME = "XGBoost"


def build_model(**params):
    defaults = dict(n_estimators=300, learning_rate=0.1, n_jobs=-1, random_state=SEED)
    return make_pipeline(XGBRegressor(**{**defaults, **params}))


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    cv_evaluate(NAME, build_model(), X_train, y_train)