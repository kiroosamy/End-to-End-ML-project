from pathlib import Path
import pandas as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
)

from base_preprocessor import (
    load_and_clean_base,
    add_base_features,
    build_preprocessor,
    CLF_NUM_FEATURES,
    CLF_CAT_FEATURES,
)

def check_overfitting(name, model, X_tr, y_tr, X_te, y_te):
    tr_auc = roc_auc_score(y_tr, model.predict_proba(X_tr)[:, 1])
    te_auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    tr_acc = accuracy_score(y_tr, model.predict(X_tr))
    te_acc = accuracy_score(y_te, model.predict(X_te))
    print(f"{name:26s} | Train AUC: {tr_auc:.4f} | Test AUC: {te_auc:.4f} | Gap: {tr_auc - te_auc:+.4f} | Train/Test Acc: {tr_acc:.4f}/{te_acc:.4f}")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "src" / "classification"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def run_classification_pipeline():
    # 1. Load and prepare
    df = add_base_features(load_and_clean_base())
    X = df[CLF_NUM_FEATURES + CLF_CAT_FEATURES]
    y = df["IsCanceled"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Preprocessing Pipeline
    preprocessor = build_preprocessor(CLF_NUM_FEATURES, CLF_CAT_FEATURES)
    X_train_prep = preprocessor.fit_transform(X_train)
    X_test_prep = preprocessor.transform(X_test)

    # Dictionary to track runs for Streamlit
    runs = []

    # --- MODEL 1: Logistic Regression ---
    print("\n--- Training Logistic Regression ---")
    log_reg_base = LogisticRegression(random_state=42, max_iter=1000)
    log_reg_base.fit(X_train_prep, y_train)

    check_overfitting("LogisticRegression_Base", log_reg_base, X_train_prep, y_train, X_test_prep, y_test)

    preds_base = log_reg_base.predict(X_test_prep)
    prob_base = log_reg_base.predict_proba(X_test_prep)[:, 1]

    print("LogReg Base Accuracy:", accuracy_score(y_test, preds_base))
    print("LogReg Base ROC-AUC:", roc_auc_score(y_test, prob_base))

    # Log base run
    runs.append(
        {
            "task": "classification",
            "model_name": "LogisticRegression_Base",
            "accuracy": accuracy_score(y_test, preds_base),
            "roc_auc": roc_auc_score(y_test, prob_base),
            "f1_score": classification_report(
                y_test, preds_base, output_dict=True
            )["1"]["f1-score"],
            "is_tuned": False,
        }
    )

    # Logistic Regression Tuning
    print("Tuning Logistic Regression...")
    param_grid_log = {"C": [0.01, 0.1, 1, 10]}
    grid_log = GridSearchCV(
        LogisticRegression(random_state=42, max_iter=2000),
        param_grid_log,
        cv=5,
        scoring="roc_auc",
    )
    grid_log.fit(X_train_prep, y_train)

    best_log = grid_log.best_estimator_
    check_overfitting("LogisticRegression_Tuned", best_log, X_train_prep, y_train, X_test_prep, y_test)
    preds_log_tuned = best_log.predict(X_test_prep)
    prob_log_tuned = best_log.predict_proba(X_test_prep)[:, 1]

    print("LogReg Tuned Best Params:", grid_log.best_params_)
    print("LogReg Tuned ROC-AUC:", roc_auc_score(y_test, prob_log_tuned))

    runs.append(
        {
            "task": "classification",
            "model_name": "LogisticRegression_Tuned",
            "accuracy": accuracy_score(y_test, preds_log_tuned),
            "roc_auc": roc_auc_score(y_test, prob_log_tuned),
            "f1_score": classification_report(
                y_test, preds_log_tuned, output_dict=True
            )["1"]["f1-score"],
            "is_tuned": True,
        }
    )

    # --- MODEL 2: Random Forest ---
    print("\n--- Training Random Forest ---")
    rf_base = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    )
    rf_base.fit(X_train_prep, y_train)
    check_overfitting("RandomForest_Base", rf_base, X_train_prep, y_train, X_test_prep, y_test)

    preds_rf_base = rf_base.predict(X_test_prep)
    prob_rf_base = rf_base.predict_proba(X_test_prep)[:, 1]

    print("Random Forest Base Accuracy:", accuracy_score(y_test, preds_rf_base))
    print("Random Forest Base ROC-AUC:", roc_auc_score(y_test, prob_rf_base))

    runs.append(
        {
            "task": "classification",
            "model_name": "RandomForest_Base",
            "accuracy": accuracy_score(y_test, preds_rf_base),
            "roc_auc": roc_auc_score(y_test, prob_rf_base),
            "f1_score": classification_report(
                y_test, preds_rf_base, output_dict=True
            )["1"]["f1-score"],
            "is_tuned": False,
        }
    )

    # Random Forest Tuning (Faster search)
    print("Tuning Random Forest...")
    param_grid_rf = {"max_depth": [10, 20], "n_estimators": [100, 200]}
    grid_rf = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid_rf,
        cv=3,
        scoring="roc_auc",
    )
    grid_rf.fit(X_train_prep, y_train)

    best_rf = grid_rf.best_estimator_
    check_overfitting("RandomForest_Tuned", best_rf, X_train_prep, y_train, X_test_prep, y_test)
    preds_rf_tuned = best_rf.predict(X_test_prep)
    prob_rf_tuned = best_rf.predict_proba(X_test_prep)[:, 1]

    print("Random Forest Tuned Best Params:", grid_rf.best_params_)
    print("Random Forest Tuned ROC-AUC:", roc_auc_score(y_test, prob_rf_tuned))

    runs.append(
        {
            "task": "classification",
            "model_name": "RandomForest_Tuned",
            "accuracy": accuracy_score(y_test, preds_rf_tuned),
            "roc_auc": roc_auc_score(y_test, prob_rf_tuned),
            "f1_score": classification_report(
                y_test, preds_rf_tuned, output_dict=True
            )["1"]["f1-score"],
            "is_tuned": True,
        }
    )

    # --- Save all 4 models as full Pipelines ---
    pipe_log_base = Pipeline([("prep", preprocessor), ("model", log_reg_base)])
    pipe_log_base.fit(X_train, y_train)
    joblib.dump(pipe_log_base, MODEL_DIR / "log_reg_base_pipe.pkl")

    pipe_log_tuned = Pipeline([("prep", preprocessor), ("model", best_log)])
    pipe_log_tuned.fit(X_train, y_train)
    joblib.dump(pipe_log_tuned, MODEL_DIR / "log_reg_tuned_pipe.pkl")

    pipe_rf_base = Pipeline([("prep", preprocessor), ("model", rf_base)])
    pipe_rf_base.fit(X_train, y_train)
    joblib.dump(pipe_rf_base, MODEL_DIR / "rf_base_pipe.pkl")

    pipe_rf_tuned = Pipeline([("prep", preprocessor), ("model", best_rf)])
    pipe_rf_tuned.fit(X_train, y_train)
    joblib.dump(pipe_rf_tuned, MODEL_DIR / "rf_tuned_pipe.pkl", compress=3)

    # Save/update runs CSV for Streamlit without duplicating models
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


if __name__ == "__main__":
    run_classification_pipeline()