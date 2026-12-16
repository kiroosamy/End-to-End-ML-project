r"""
CSE382 Simple End-to-End GUI — City Hotel Booking Demand (H2.csv)

Launch with ml_env:
    & 'C:\Users\kiro1\anaconda3\envs\ml_env\python.exe' -m streamlit run app.py
"""
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.base_preprocessor import (
    CLF_CAT_FEATURES,
    CLF_NUM_FEATURES,
    DATA_PATH,
    MONTH_MAP,
    add_base_features,
    load_and_clean_base,
)


# =============================================================================
# Helpers (Artifact Discovery, Caching & Feature Alignment)
# =============================================================================
def find_file(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner="Loading H2.csv...")
def load_data():
    if not DATA_PATH.exists():
        return None, None
    raw = pd.read_csv(DATA_PATH)
    clean = add_base_features(load_and_clean_base(DATA_PATH))
    return raw, clean


@st.cache_resource
def load_artifact(path_str: str):
    return joblib.load(Path(path_str))


def read_csv(candidates: list[Path]) -> pd.DataFrame | None:
    p = find_file(candidates)
    return pd.read_csv(p) if p else None


def read_json(candidates: list[Path]) -> dict | None:
    p = find_file(candidates)
    return json.loads(p.read_text(encoding="utf-8")) if p else None


def align_features(df_feat: pd.DataFrame, pipe, fallback: list[str]) -> pd.DataFrame:
    expected = getattr(pipe, "feature_names_in_", None)
    if expected is None and hasattr(pipe, "named_steps"):
        first_step = next(iter(pipe.named_steps.values()))
        expected = getattr(first_step, "feature_names_in_", None)
    cols = list(expected) if expected is not None else fallback
    return df_feat[cols]


def run_script(cmd: list[str], cwd: Path):
    """Run a Python script and stream stdout/stderr live inside Streamlit."""
    log_box = st.empty()
    lines = []
    stream_cmd = [cmd[0], "-u", *cmd[1:]]
    proc = subprocess.Popen(
        stream_cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line.rstrip())
        log_box.code("\n".join(lines[-30:]), language="text")
    ret = proc.wait()
    if ret == 0:
        st.success("Completed successfully.")
        st.cache_resource.clear()
        st.cache_data.clear()
    else:
        st.error(f"Script failed (exit code {ret}).")


def clean_text(value: str, default: str) -> str:
    text = value.strip()
    return text if text else default


def booking_form(key: str, include_adr: bool = False) -> pd.DataFrame | None:
    """Flexible booking input form accepting any year, numeric value, or custom category."""
    with st.form(key):
        st.caption(
            "All numeric and categorical fields accept custom values beyond the training data "
            "(unseen categories are handled safely by the saved OneHotEncoder)."
        )
        c1, c2, c3 = st.columns(3)

        with c1:
            lead_time = st.number_input("Lead Time (days)", min_value=0, value=60, step=1)
            year = st.number_input("Arrival Year", min_value=1900, max_value=2100, value=2017, step=1)
            month = st.selectbox("Arrival Month", list(MONTH_MAP.keys()), index=6)
            wknd_nights = st.number_input("Weekend Nights", min_value=0, value=1, step=1)
            week_nights = st.number_input("Weekday Nights", min_value=0, value=3, step=1)
            adults = st.number_input("Adults", min_value=1, value=2, step=1)
            children = st.number_input("Children", min_value=0, value=0, step=1)
            babies = st.number_input("Babies", min_value=0, value=0, step=1)

        with c2:
            meal = st.text_input("Meal", value="BB", help="Examples: BB, HB, SC, FB, Undefined")
            country = st.text_input("Country", value="PRT", help="Examples: PRT, GBR, FRA, ESP, DEU, EGY, USA")
            segment = st.text_input(
                "Market Segment",
                value="Online TA",
                help="Examples: Online TA, Offline TA/TO, Groups, Direct, Corporate, Aviation",
            )
            channel = st.text_input(
                "Distribution Channel",
                value="TA/TO",
                help="Examples: TA/TO, Direct, Corporate, GDS",
            )
            room = st.text_input(
                "Reserved Room Type",
                value="A",
                help="Examples: A, B, C, D, E, F, G",
            )
            deposit = st.text_input(
                "Deposit Type",
                value="No Deposit",
                help="Examples: No Deposit, Non Refund, Refundable",
            )
            cust_type = st.text_input(
                "Customer Type",
                value="Transient",
                help="Examples: Transient, Transient-Party, Contract, Group",
            )

        with c3:
            is_rep = st.checkbox("Repeated Guest", value=False)
            prev_can = st.number_input("Previous Cancellations", min_value=0, value=0, step=1)
            prev_ok = st.number_input("Previous Non-Canceled", min_value=0, value=0, step=1)
            agent = st.text_input("Agent ID", value="9", help="Enter any Agent ID or No_Agent")
            company = st.text_input("Company ID", value="No_Company", help="Enter any Company ID or No_Company")
            special_req = st.number_input("Special Requests", min_value=0, value=1, step=1)
            parking = st.number_input("Car Parking Spaces", min_value=0, value=0, step=1)
            changes = st.number_input("Booking Changes", min_value=0, value=0, step=1)
            wait_days = st.number_input("Days in Waiting List", min_value=0, value=0, step=1)
            adr = (
                st.number_input("ADR (EUR/night)", min_value=0.0, value=105.0, step=1.0)
                if include_adr
                else 105.0
            )

        submitted = st.form_submit_button("Run Prediction", type="primary")

    if not submitted:
        return None

    row = {
        "LeadTime": int(lead_time),
        "ArrivalDateYear": int(year),
        "ArrivalDateMonth": month,
        "StaysInWeekendNights": int(wknd_nights),
        "StaysInWeekNights": int(week_nights),
        "Adults": int(adults),
        "Children": int(children),
        "Babies": int(babies),
        "Meal": clean_text(meal, "Unknown"),
        "Country": clean_text(country, "Unknown"),
        "MarketSegment": clean_text(segment, "Unknown"),
        "DistributionChannel": clean_text(channel, "Unknown"),
        "IsRepeatedGuest": int(is_rep),
        "PreviousCancellations": int(prev_can),
        "PreviousBookingsNotCanceled": int(prev_ok),
        "ReservedRoomType": clean_text(room, "Unknown"),
        "BookingChanges": int(changes),
        "DepositType": clean_text(deposit, "Unknown"),
        "Agent": clean_text(agent, "No_Agent"),
        "Company": clean_text(company, "No_Company"),
        "DaysInWaitingList": int(wait_days),
        "CustomerType": clean_text(cust_type, "Unknown"),
        "ADR": float(adr),
        "RequiredCarParkingSpaces": int(parking),
        "TotalOfSpecialRequests": int(special_req),
    }
    return add_base_features(pd.DataFrame([row]))


# =============================================================================
# Pages
# =============================================================================
def page_eda(raw_df, clean_df):
    st.header("1. Dataset Overview & EDA")
    if raw_df is None:
        st.error(f"Dataset not found at {DATA_PATH}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Bookings (Raw)", f"{len(raw_df):,}")
    c2.metric("Cleaned Bookings", f"{len(clean_df):,}")
    c3.metric("Cancellation Rate", f"{clean_df['IsCanceled'].mean() * 100:.1f}%")
    c4.metric("Median ADR", f"€{clean_df['ADR'].median():.2f}")

    st.subheader("Sample Rows")
    st.dataframe(clean_df.head(20))

    st.subheader("Summary Statistics")
    st.dataframe(clean_df.describe().T.round(2))

    st.subheader("EDA Plots")
    eda_dir = PROJECT_ROOT / "outputs" / "eda_plots"
    plots = sorted(eda_dir.glob("*.png")) if eda_dir.exists() else []
    if plots:
        cols = st.columns(2)
        for i, p in enumerate(plots):
            cols[i % 2].image(str(p), caption=p.stem.replace("_", " ").title())
    else:
        st.info("No EDA plots found in `outputs/eda_plots/`.")


def page_models_and_tuning():
    st.header("2. Model Comparison, Tuning & Saved Artifacts")

    # --- Classification comparison ---
    st.subheader("Classification Models (IsCanceled)")
    clf_runs = read_csv([PROJECT_ROOT / "src" / "model_runs.csv"])
    dt_runs = read_csv([PROJECT_ROOT / "outputs" / "decision_tree" / "results.csv"])
    if clf_runs is not None:
        st.dataframe(clf_runs.round(4), hide_index=True)
    if dt_runs is not None:
        st.write("**Decision Tree (Baseline, Tuned, PCA & LDA):**")
        st.dataframe(dt_runs.round(4), hide_index=True)

    c1, c2 = st.columns(2)
    roc_img = find_file([PROJECT_ROOT / "outputs" / "classification" / "roc_curves.png"])
    cm_img = find_file([PROJECT_ROOT / "outputs" / "classification" / "confusion_matrix_rf_tuned.png"])
    if roc_img:
        c1.image(str(roc_img), caption="ROC Curve Comparison")
    if cm_img:
        c2.image(str(cm_img), caption="Confusion Matrix (Random Forest Tuned)")

    # --- Regression comparison & tuning ---
    st.subheader("Regression Models & Tuning (ADR)")
    reg_dir = PROJECT_ROOT / "outputs" / "regression"
    reg_final = read_json([reg_dir / "final_test_metrics.json"])
    if reg_final:
        st.success(
            f"Selected Regression Model: **{reg_final['model']}** | "
            f"Test RMSE: **{reg_final['test_RMSE']}** | MAE: **{reg_final['test_MAE']}** | R²: **{reg_final['test_R2']}**"
        )

    tuning_rows = []
    for m in ["LinearRegression", "RandomForest", "XGBoost"]:
        data = read_json([reg_dir / f"{m}_best_params.json"])
        if data:
            tuning_rows.append({
                "Model": data.get("model", m),
                "Best Tuning CV RMSE": data.get("best_tuning_cv_rmse"),
                "Tuning Time (s)": data.get("tuning_time_s"),
                "Best Params": json.dumps(data.get("best_params", {})),
            })
    if tuning_rows:
        st.dataframe(pd.DataFrame(tuning_rows), hide_index=True)
    else:
        st.info("No regression tuning JSONs found in `outputs/regression/` yet.")

    # --- Train or Reload Artifacts ---
    st.subheader("Load Saved Artifacts or Train Models")
    if st.button("Reload Saved Artifacts"):
        st.cache_resource.clear()
        st.success("Artifact cache cleared — saved models will reload on next prediction.")

    scripts = {
        "Train Classification (LogReg + RandomForest)": ([sys.executable, "-m", "src.classification.classification"], PROJECT_ROOT),
        "Train Classification (Decision Tree + PCA/LDA)": ([sys.executable, "-m", "src.classification.train_decision_tree"], PROJECT_ROOT),
        "Tune Regression (Linear / Ridge)": ([sys.executable, "-m", "src.regression.linear_reg.reg_linear"], PROJECT_ROOT),
        "Tune Regression (Random Forest)": ([sys.executable, "-m", "src.regression.rf_reg.reg_random_forest"], PROJECT_ROOT),
        "Tune Regression (XGBoost)": ([sys.executable, "-m", "src.regression.xgboost_reg.reg_xgboost"], PROJECT_ROOT),
        "Export Final Regression Pipeline": ([sys.executable, "-m", "src.regression.xgboost_reg.reg_final"], PROJECT_ROOT),
    }
    choice = st.selectbox("Select training/tuning script:", list(scripts.keys()))
    if st.button("Run Selected Script"):
        cmd, cwd = scripts[choice]
        run_script(cmd, cwd)


def page_predict_adr():
    st.header("3. Predict ADR (Regression)")
    reg_path = find_file([PROJECT_ROOT / "artifacts" / "regression_model.joblib"])
    reg_metrics = read_json([PROJECT_ROOT / "outputs" / "regression" / "final_test_metrics.json"])

    if reg_path is None:
        st.warning(
            "Saved regression artifact not found (`artifacts/regression_model.joblib`). "
            "Run **Export Final Regression Pipeline** in page 2 first."
        )
        return

    if reg_metrics:
        st.info(
            f"Loaded Model: **{reg_metrics['model']}** | "
            f"Test RMSE: €{reg_metrics['test_RMSE']} | Test MAE: €{reg_metrics['test_MAE']} | Test R²: {reg_metrics['test_R2']}"
        )

    feat_df = booking_form("adr_form", include_adr=False)
    if feat_df is not None:
        obj = load_artifact(str(reg_path))
        pipe = obj["pipeline"] if isinstance(obj, dict) else obj
        fallback = obj.get("num_features", []) + obj.get("cat_features", []) if isinstance(obj, dict) else []
        X_in = align_features(feat_df, pipe, fallback)
        pred_adr = float(pipe.predict(X_in)[0])
        st.metric("Predicted Average Daily Rate (ADR)", f"€{pred_adr:.2f} / night")


def page_predict_cancel():
    st.header("4. Predict Cancellation (Classification)")
    available = {
        "Random Forest (Tuned)": find_file([PROJECT_ROOT / "src" / "classification" / "rf_tuned_pipe.pkl"]),
        "Logistic Regression (Tuned)": find_file([PROJECT_ROOT / "src" / "classification" / "log_reg_tuned_pipe.pkl"]),
        "Decision Tree (Tuned)": find_file([PROJECT_ROOT / "artifacts" / "decision_tree.joblib"]),
    }
    available = {k: v for k, v in available.items() if v is not None}

    if not available:
        st.warning("No saved classification models found. Run classification training in page 2 first.")
        return

    model_label = st.selectbox("Selected Classification Model", list(available.keys()))
    runs_df = read_csv([PROJECT_ROOT / "src" / "model_runs.csv"])
    if runs_df is not None and "Random Forest" in model_label:
        row = runs_df[runs_df["model_name"] == "RandomForest_Tuned"]
        if not row.empty:
            r = row.iloc[0]
            st.info(f"Test ROC-AUC: **{r['roc_auc']:.4f}** | F1: **{r['f1_score']:.4f}** | Accuracy: **{r['accuracy']:.4f}**")

    feat_df = booking_form("clf_form", include_adr=True)
    if feat_df is not None:
        pipe = load_artifact(str(available[model_label]))
        X_in = align_features(feat_df, pipe, CLF_NUM_FEATURES + CLF_CAT_FEATURES)
        prob = float(pipe.predict_proba(X_in)[0, 1])
        pred = int(pipe.predict(X_in)[0])
        status = "Canceled (1)" if pred == 1 else "Not Canceled (0)"
        st.metric("Prediction", status, f"Cancellation Probability: {prob * 100:.1f}%")
        st.progress(min(max(prob, 0.0), 1.0))


def page_clustering():
    st.header("5. Clustering Analysis")

    algo = st.selectbox("Choose Clustering Algorithm to Inspect", ["K-Means", "DBSCAN", "Agglomerative"])

    if algo == "K-Means":
        res_dirs = [
            PROJECT_ROOT / "outputs" / "clustering" / "results",
            PROJECT_ROOT / "src" / "clustering" / "outputs" / "clustering" / "results",
        ]
        plot_dirs = [
            PROJECT_ROOT / "outputs" / "clustering" / "plots",
            PROJECT_ROOT / "src" / "clustering" / "outputs" / "clustering" / "plots",
        ]
        comp = read_csv([d / "kmeans_baseline_vs_tuned.csv" for d in res_dirs])
        prof = read_csv([d / "kmeans_numerical_profiles.csv" for d in res_dirs])
        pca_img = find_file([d / "kmeans_pca_clusters.png" for d in plot_dirs])
        if comp is not None:
            st.subheader("Baseline vs. Tuned K-Means")
            st.dataframe(comp.round(4), hide_index=True)
        if pca_img:
            st.image(str(pca_img), caption="K-Means 2D PCA Visualization")
        if prof is not None:
            st.subheader("Cluster Profiles")
            st.dataframe(prof, hide_index=True)
        if comp is None and pca_img is None:
            st.info("K-Means outputs not generated yet.")
        if st.button("Run K-Means Script"):
            run_script([sys.executable, "-m", "src.clustering.kmeans.kmeans"], PROJECT_ROOT)

    elif algo == "DBSCAN":
        db_dirs = [
            PROJECT_ROOT / "outputs" / "clustering" / "dbscan",
            PROJECT_ROOT / "src" / "clustering" / "dbscan" / "outputs" / "clustering" / "dbscan",
        ]
        comp = read_csv([d / "dbscan_baseline_vs_tuned.csv" for d in db_dirs])
        prof = read_csv([d / "dbscan_cluster_profiles.csv" for d in db_dirs])
        pca_img = find_file([d / "dbscan_pca_2d.png" for d in db_dirs])
        if comp is not None:
            st.subheader("Baseline vs. Tuned DBSCAN")
            st.dataframe(comp.round(4), hide_index=True)
        if pca_img:
            st.image(str(pca_img), caption="DBSCAN 2D PCA Visualization")
        if prof is not None:
            st.subheader("Cluster Profiles (-1 = Noise)")
            st.dataframe(prof, hide_index=True)
        if st.button("Run DBSCAN Script"):
            run_script([sys.executable, "-m", "src.clustering.dbscan.dbscan_model"], PROJECT_ROOT)

    else:
        agg_dirs = [
            PROJECT_ROOT / "outputs" / "clustering" / "agglomerative",
            PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "outputs" / "clustering",
            PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "outputs",
        ]
        comp = read_csv([d / "agglomerative_baseline_vs_optimized.csv" for d in agg_dirs])
        prof = read_csv([d / "agglomerative_profile_numeric.csv" for d in agg_dirs])
        pca_img = find_file([d / "agglomerative_pca.png" for d in agg_dirs])
        dend_img = find_file([d / "agglomerative_dendrogram.png" for d in agg_dirs])
        if comp is not None:
            st.subheader("Baseline vs. Optimized Agglomerative")
            st.dataframe(comp.round(4), hide_index=True)
        c1, c2 = st.columns(2)
        if pca_img:
            c1.image(str(pca_img), caption="Agglomerative 2D PCA")
        if dend_img:
            c2.image(str(dend_img), caption="Dendrogram")
        if prof is not None:
            st.subheader("Cluster Profiles")
            st.dataframe(prof, hide_index=True)
        if st.button("Run Agglomerative Pipeline"):
            agg_src = PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "src"
            res_csv = PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "outputs" / "clustering" / "agglomerative_results.csv"
            if not res_csv.exists():
                run_script([sys.executable, "agglomerative.py"], agg_src)
            run_script([sys.executable, "agglomerative_final.py"], agg_src)


# =============================================================================
# Main
# =============================================================================
def main():
    st.set_page_config(page_title="CSE382 City Hotel ML App", layout="wide")
    st.title("City Hotel (H2) — Machine Learning Application")

    raw_df, clean_df = load_data()

    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Dataset & EDA",
            "2. Models, Tuning & Artifacts",
            "3. Predict ADR (Regression)",
            "4. Predict Cancellation (Classification)",
            "5. Clustering Analysis",
        ],
    )

    if page.startswith("1."):
        page_eda(raw_df, clean_df)
    elif page.startswith("2."):
        page_models_and_tuning()
    elif page.startswith("3."):
        page_predict_adr()
    elif page.startswith("4."):
        page_predict_cancel()
    else:
        page_clustering()


if __name__ == "__main__":
    main()