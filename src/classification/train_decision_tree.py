"""Decision Tree for IsCanceled. Prediction point: booking time."""
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.base_preprocessor import (CLF_CAT_FEATURES, CLF_NUM_FEATURES, add_base_features,
                               build_preprocessor, load_and_clean_base)

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "decision_tree"
ART = ROOT / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)
ART.mkdir(exist_ok=True)

# Not known (or not reliable) at booking time
LEAKY = {"BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces", "Country"}
NUM = [c for c in CLF_NUM_FEATURES if c not in LEAKY]
CAT = [c for c in CLF_CAT_FEATURES if c not in LEAKY]


def make_pipeline(reducer=None, **params):
    # Trees do not need scaling, but PCA and LDA do
    steps = [("prep", build_preprocessor(NUM, CAT, scale_numeric=reducer is not None))]
    if reducer is not None:
        steps.append(("reduce", reducer))
    steps.append(("clf", DecisionTreeClassifier(random_state=SEED, **params)))
    return Pipeline(steps)


def main():
    df = add_base_features(load_and_clean_base())
    X, y = df[NUM + CAT], df["IsCanceled"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Tuning uses the training set only
    search = RandomizedSearchCV(
        make_pipeline(),
        {
            "clf__criterion": ["gini", "entropy"],
            "clf__max_depth": [5, 8, 10, 12, 15, 20, 25, None],
            "clf__min_samples_split": [2, 10, 20, 50],
            "clf__min_samples_leaf": [1, 5, 10, 20, 50],
            "clf__class_weight": [None, "balanced"],
            "clf__ccp_alpha": [0.0, 0.00001, 0.0001, 0.001],
        },
        n_iter=40, scoring="f1", cv=cv, random_state=SEED, n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    print("Best params:", best)

    (OUT / "best_params.json").write_text(json.dumps({
        "scoring": "f1", "cv_folds": 5, "n_iter": 40,
        "search_space": search.param_distributions,
        "best_params": best,
    }, indent=2))
    pd.DataFrame(search.cv_results_).to_csv(OUT / "search_results.csv", index=False)

    models = {
        "baseline": make_pipeline(),
        "tuned": make_pipeline(**best),
        "tuned_pca": make_pipeline(PCA(n_components=0.95, random_state=SEED), **best),
        "tuned_lda": make_pipeline(LinearDiscriminantAnalysis(), **best),
    }

    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"], n_jobs=-1)
        start = time.time()
        model.fit(X_train, y_train)
        seconds = time.time() - start
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "cv_f1": scores["test_f1"].mean(),
            "cv_roc_auc": scores["test_roc_auc"].mean(),
            "train_f1": f1_score(y_train, model.predict(X_train)),
            "test_accuracy": accuracy_score(y_test, pred),
            "test_precision": precision_score(y_test, pred),
            "test_recall": recall_score(y_test, pred),
            "test_f1": f1_score(y_test, pred),
            "test_roc_auc": roc_auc_score(y_test, proba),
            "test_pr_auc": average_precision_score(y_test, proba),
            "train_seconds": seconds,
        })
        ConfusionMatrixDisplay.from_predictions(y_test, pred)
        plt.title(name)
        plt.savefig(OUT / f"confusion_{name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    results = pd.DataFrame(rows).set_index("model").round(4)
    results.to_csv(OUT / "results.csv")
    print(results.T)
    print("PCA components:", models["tuned_pca"].named_steps["reduce"].n_components_)

    tuned = models["tuned"]
    names = tuned.named_steps["prep"].get_feature_names_out()
    importances = pd.Series(tuned.named_steps["clf"].feature_importances_, index=names)
    top = importances.sort_values(ascending=False).head(15)
    print(top.round(3))
    top[::-1].plot.barh(figsize=(8, 6))
    plt.savefig(OUT / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(20, 9))
    plot_tree(tuned.named_steps["clf"], max_depth=3, feature_names=list(names),
              class_names=["Not canceled", "Canceled"], filled=True, fontsize=8)
    plt.savefig(OUT / "tree_top_levels.png", dpi=150, bbox_inches="tight")
    plt.close()

    joblib.dump(tuned, ART / "decision_tree.joblib")


if __name__ == "__main__":
    main()
