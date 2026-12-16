from pathlib import Path
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.base_preprocessor import (
    load_and_clean_base,
    add_base_features,
    CLF_NUM_FEATURES,
    CLF_CAT_FEATURES,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "src" / "classification"
OUT_DIR = PROJECT_ROOT / "outputs" / "classification"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_classification_plots():
    # 1. Recreate the exact same held-out test split
    df = add_base_features(load_and_clean_base())
    X = df[CLF_NUM_FEATURES + CLF_CAT_FEATURES]
    y = df["IsCanceled"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Load all 4 saved Pipelines (smoke test for Streamlit)
    models = {
        "Logistic Regression (Base)": joblib.load(MODEL_DIR / "log_reg_base_pipe.pkl"),
        "Logistic Regression (Tuned)": joblib.load(MODEL_DIR / "log_reg_tuned_pipe.pkl"),
        "Random Forest (Base)": joblib.load(MODEL_DIR / "rf_base_pipe.pkl"),
        "Random Forest (Tuned)": joblib.load(MODEL_DIR / "rf_tuned_pipe.pkl"),
    }

    # --- Plot 1: 4-Model ROC Curve Comparison ---
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, pipe in models.items():
        probs = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, linewidth=2, label=f"{label} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess")
    ax.set_title("ROC Curve Comparison — Hotel Cancellation Models")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "roc_curves.png", dpi=200)
    plt.close(fig)

    # --- Plot 2: Confusion Matrix (Best Model: Random Forest Tuned) ---
    best_pipe = models["Random Forest (Tuned)"]
    y_pred = best_pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Canceled (0)", "Canceled (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Confusion Matrix — Random Forest (Tuned)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "confusion_matrix_rf_tuned.png", dpi=200)
    plt.close(fig)

    # --- Plot 3: Top 15 Feature Importances (Random Forest Tuned) ---
    prep = best_pipe.named_steps["prep"]
    rf_model = best_pipe.named_steps["model"]
    importances = rf_model.feature_importances_
    feature_names = [
        name.split("__", 1)[-1] for name in prep.get_feature_names_out()
    ]

    top_idx = np.argsort(importances)[-15:]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [feature_names[i] for i in top_idx],
        importances[top_idx],
        color="#2b6cb0",
    )
    ax.set_title("Top 15 Feature Importances — Random Forest (Tuned)")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_importance_rf_tuned.png", dpi=200)
    plt.close(fig)

    print(f"Saved 3 plots to: {OUT_DIR}")


if __name__ == "__main__":
    generate_classification_plots()