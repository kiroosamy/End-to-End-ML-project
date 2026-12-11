#Linear Regression (baseline model)
from sklearn.linear_model import LinearRegression

from reg_common import cv_evaluate, get_split, make_pipeline

NAME = "LinearRegression"


def build_model():
    return make_pipeline(LinearRegression())


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_split()
    cv_evaluate(NAME, build_model(), X_train, y_train)