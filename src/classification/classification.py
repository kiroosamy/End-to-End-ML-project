import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from src.base_preprocessor import (
    CLF_CAT_FEATURES,
    CLF_NUM_FEATURES,
    add_base_features,
    build_preprocessor,
    load_and_clean_base,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "src" / "classification"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def check_overfitting(name, model, X_tr, y_tr, X_te, y_te):
    tr_auc = roc_auc_score(y_tr, model.predict_proba(X_tr)[:, 1])
    te_auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    tr_acc = accuracy_score(y_tr, model.predict(X_tr))
    te_acc = accuracy_score(y_te, model.predict(X_te))
    print(
        f"{name:26s} | Train AUC: {tr_auc:.4f} | Test AUC: {te_auc:.4f} "
        f"| Gap: {tr_auc - te_auc:+.4f} | Train/Test Acc: {tr_acc:.4f}/{te_acc:.4f}"
    )
    return tr_auc


def evaluate_and_save_pipeline(
    model_name,
    estimator,
    preprocessor,
    X_train,
    y_train,
    X_test,
    y_test,
    save_path,
    is_tuned,
    params_summary,
):
    """Run leakage-free 5-fold CV, fit full pipeline, log all metrics, and save compressed artifact."""
    pipe = Pipeline([
        ("prep", clone(preprocessor)),
        ("model", clone(estimator)),
    ])

    # 1. Consistent 5-fold Stratified CV on training set only (preprocessing fit inside each fold)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")

    # 2. Fit full pipeline on training data and measure training time
    start_time = time.perf_counter()
    pipe.fit(X_train, y_train)
    train_time_sec = round(time.perf_counter() - start_time, 3)

    # 3. Overfitting check + held-out test-set evaluation
    tr_auc = check_overfitting(model_name, pipe, X_train, y_train, X_test, y_test)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics = {
        "task": "classification",
        "model_name": model_name,
        "is_tuned": is_tuned,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "pr_auc": average_precision_score(y_test, y_prob),
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std": float(cv_scores.std()),
        "train_roc_auc": float(tr_auc),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "train_time_sec": train_time_sec,
        "best_params": params_summary,
    }

    # 4. Save compressed pipeline for local inference / Streamlit
    joblib.dump(pipe, save_path, compress=3)

    print(
        f"  -> CV AUC: {metrics['cv_roc_auc_mean']:.4f} ± {metrics['cv_roc_auc_std']:.4f} "
        f"| PR-AUC: {metrics['pr_auc']:.4f} | Prec: {metrics['precision']:.4f} "
        f"| Rec: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} "
        f"| Time: {train_time_sec:.2f}s"
    )
    return metrics


def run_classification_pipeline():
    # 1. Load and split data
    df = add_base_features(load_and_clean_base())
    X = df[CLF_NUM_FEATURES + CLF_CAT_FEATURES]
    y = df["IsCanceled"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(CLF_NUM_FEATURES, CLF_CAT_FEATURES)
    runs = []

    # --- MODEL 1: Logistic Regression (Base & Tuned) ---
    print("\n--- Logistic Regression ---")
    log_reg_base = LogisticRegression(random_state=42, max_iter=1000)
    runs.append(
        evaluate_and_save_pipeline(
            model_name="LogisticRegression_Base",
            estimator=log_reg_base,
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            save_path=MODEL_DIR / "log_reg_base_pipe.pkl",
            is_tuned=False,
            params_summary="default (C=1.0, max_iter=1000)",
        )
    )

    print("Tuning Logistic Regression...")
    param_grid_log = {"model__C": [0.01, 0.1, 1, 10]}
    grid_log = GridSearchCV(
        Pipeline([
            ("prep", clone(preprocessor)),
            ("model", LogisticRegression(random_state=42, max_iter=2000)),
        ]),
        param_grid_log,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="roc_auc",
        refit=False,
    )
    grid_log.fit(X_train, y_train)
    best_log_params = {
        k.replace("model__", ""): v for k, v in grid_log.best_params_.items()
    }
    print("LogReg Tuned Best Params:", best_log_params)

    best_log = LogisticRegression(random_state=42, max_iter=2000, **best_log_params)
    runs.append(
        evaluate_and_save_pipeline(
            model_name="LogisticRegression_Tuned",
            estimator=best_log,
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            save_path=MODEL_DIR / "log_reg_tuned_pipe.pkl",
            is_tuned=True,
            params_summary=", ".join(f"{k}={v}" for k, v in best_log_params.items()),
        )
    )

    # --- MODEL 2: Random Forest (Base & Tuned) ---
    print("\n--- Random Forest ---")
    rf_base = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    )
    runs.append(
        evaluate_and_save_pipeline(
            model_name="RandomForest_Base",
            estimator=rf_base,
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            save_path=MODEL_DIR / "rf_base_pipe.pkl",
            is_tuned=False,
            params_summary="n_estimators=100, max_depth=10",
        )
    )

    print("Tuning Random Forest...")
    param_grid_rf = {
        "model__max_depth": [10, 20],
        "model__n_estimators": [100, 200],
    }
    grid_rf = GridSearchCV(
        Pipeline([
            ("prep", clone(preprocessor)),
            ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
        ]),
        param_grid_rf,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring="roc_auc",
        refit=False,
    )
    grid_rf.fit(X_train, y_train)
    best_rf_params = {
        k.replace("model__", ""): v for k, v in grid_rf.best_params_.items()
    }
    print("Random Forest Tuned Best Params:", best_rf_params)

    best_rf = RandomForestClassifier(random_state=42, n_jobs=-1, **best_rf_params)
    runs.append(
        evaluate_and_save_pipeline(
            model_name="RandomForest_Tuned",
            estimator=best_rf,
            preprocessor=preprocessor,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            save_path=MODEL_DIR / "rf_tuned_pipe.pkl",
            is_tuned=True,
            params_summary=", ".join(f"{k}={v}" for k, v in best_rf_params.items()),
        )
    )

    # --- Save/update runs CSV without duplicating models ---
    runs_df = pd.DataFrame(runs)
    runs_csv_path = PROJECT_ROOT / "src" / "model_runs.csv"
    if runs_csv_path.exists():
        existing_df = pd.read_csv(runs_csv_path)
        combined_df = pd.concat([existing_df, runs_df], ignore_index=True)
        combined_df = combined_df.drop_duplicates(
            subset=["task", "model_name"], keep="last"
        )
    else:
        combined_df = runs_df
    combined_df.to_csv(runs_csv_path, index=False)
    print(f"\nSaved updated classification metrics to: {runs_csv_path}")


if __name__ == "__main__":
    run_classification_pipeline()