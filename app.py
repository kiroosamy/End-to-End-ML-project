r"""
CSE382 Simple End-to-End GUI — City Hotel Booking Demand (H2.csv)

Launch with ml_env:
    & 'C:\Users\kiro1\anaconda3\envs\ml_env\python.exe' -m streamlit run app.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.neighbors import NearestNeighbors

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

KMEANS_NUM_FEATURES = [
    "LeadTime", "ADR", "TotalNights", "TotalGuests", "Children",
    "TotalOfSpecialRequests", "IsRepeatedGuest", "PrevCancelRatio",
    "RequiredCarParkingSpaces", "ArrivalMonthSin", "ArrivalMonthCos",
]
KMEANS_CAT_FEATURES = ["MarketSegment", "CustomerType", "DepositType", "Meal"]

DBSCAN_NUM_FEATURES = [
    "LeadTime", "ADR", "TotalNights", "StaysInWeekendNights", "TotalGuests",
    "Children", "TotalOfSpecialRequests", "IsRepeatedGuest", "PrevCancelRatio",
    "RequiredCarParkingSpaces", "ArrivalMonthSin", "ArrivalMonthCos",
]
DBSCAN_CAT_FEATURES = KMEANS_CAT_FEATURES


# =============================================================================
# Helpers (Artifact Discovery, Caching, Feature Alignment & Script Runner)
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


def _to_dense(matrix) -> np.ndarray:
    arr = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    return np.asarray(arr, dtype=np.float64)


def _get_used_columns(pipe) -> set[str] | None:
    ct = pipe
    if hasattr(pipe, "named_steps"):
        ct = next(iter(pipe.named_steps.values()))
    if not hasattr(ct, "transformers_"):
        return None
    used: set[str] = set()
    for name, trans, cols in ct.transformers_:
        if name == "remainder" or trans == "drop":
            continue
        if isinstance(cols, str):
            used.add(cols)
        else:
            used.update(cols)
    return used


def align_features(df_feat: pd.DataFrame, pipe, fallback: list[str]) -> pd.DataFrame:
    """Align input DataFrame to pipeline columns while filling dropped remainder cols with NaN."""
    expected = getattr(pipe, "feature_names_in_", None)
    if expected is None and hasattr(pipe, "named_steps"):
        first_step = next(iter(pipe.named_steps.values()))
        expected = getattr(first_step, "feature_names_in_", None)
    cols = list(expected) if expected is not None else fallback

    df_out = df_feat.copy()
    missing = [c for c in cols if c not in df_out.columns]
    if missing:
        used = _get_used_columns(pipe)
        if used is not None:
            missing_used = [c for c in missing if c in used]
            if missing_used:
                raise ValueError(f"Missing required model features: {missing_used}")
        for col in missing:
            df_out[col] = np.nan

    return df_out[cols]


def run_script(cmd: list[str], cwd: Path):
    """Run a Python script with immediate feedback and live UTF-8 stdout/stderr streaming."""
    status = st.info(f"Running: `{' '.join(cmd[1:])}` — loading imports and dataset...")
    log_box = st.empty()
    lines = []
    stream_cmd = [cmd[0], "-u", *cmd[1:]]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}

    with st.spinner("Executing script (this may take 1–4 minutes)..."):
        proc = subprocess.Popen(
            stream_cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line.rstrip())
            log_box.code("\n".join(lines[-30:]), language="text")
        ret = proc.wait()

    status.empty()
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
            room = st.text_input("Reserved Room Type", value="A", help="Examples: A, B, C, D, E, F, G")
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
# Clustering Assignment Helpers (K-Means, DBSCAN & Agglomerative)
# =============================================================================
def predict_kmeans_booking(feat_df: pd.DataFrame, model_path: Path, prep_path: Path) -> int:
    km_model = load_artifact(str(model_path))
    km_prep = load_artifact(str(prep_path))
    X_in = align_features(feat_df, km_prep, KMEANS_NUM_FEATURES + KMEANS_CAT_FEATURES)
    X_vec = _to_dense(km_prep.transform(X_in))
    return int(km_model.predict(X_vec)[0])


def predict_dbscan_booking(feat_df: pd.DataFrame, bundle_path: Path) -> tuple[int, float, float]:
    """Assign booking to nearest DBSCAN core point if within eps, else -1 (noise)."""
    bundle = load_artifact(str(bundle_path))
    prep = bundle["preprocessor"]
    pca = bundle["pca"]
    model = bundle["dbscan"]
    X_fit = bundle["X_fit"]
    eps = float(bundle["eps"])

    X_in = align_features(feat_df, prep, DBSCAN_NUM_FEATURES + DBSCAN_CAT_FEATURES)
    X_pca = pca.transform(_to_dense(prep.transform(X_in)))

    core_X = X_fit[model.core_sample_indices_]
    core_labels = model.labels_[model.core_sample_indices_]
    nn = NearestNeighbors(n_neighbors=1).fit(core_X)
    dist, idx = nn.kneighbors(X_pca)
    nearest_dist = float(dist[0, 0])
    cluster = -1 if nearest_dist > eps else int(core_labels[idx[0, 0]])
    return cluster, nearest_dist, eps


@st.cache_resource
def _load_agg_centroid_index(prep_path_str: str, labels_path_str: str, metric: str):
    """Build cached nearest-centroid index from Agglomerative's saved preprocessor & labels."""
    agg_src = str(PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "src")
    if agg_src not in sys.path:
        sys.path.append(agg_src)

    agg_prep = joblib.load(Path(prep_path_str))
    labels_df = pd.read_csv(Path(labels_path_str))
    fallback = [c for c in labels_df.columns if c not in {"row_id", "Cluster"}]
    X_ref = _to_dense(agg_prep.transform(align_features(labels_df, agg_prep, fallback)))
    y_ref = labels_df["Cluster"].to_numpy()

    cluster_ids = sorted(np.unique(y_ref).tolist())
    centroids = np.vstack([X_ref[y_ref == cid].mean(axis=0) for cid in cluster_ids])
    valid_metric = metric if metric in {"euclidean", "manhattan", "cosine"} else "euclidean"
    nn = NearestNeighbors(n_neighbors=1, metric=valid_metric).fit(centroids)
    return agg_prep, nn, cluster_ids, valid_metric


def predict_agglomerative_booking(
    feat_df: pd.DataFrame,
    prep_path: Path,
    labels_path: Path,
    metric: str = "euclidean",
) -> tuple[int, float, str]:
    agg_prep, nn, cluster_ids, used_metric = _load_agg_centroid_index(
        str(prep_path), str(labels_path), metric
    )
    X_in = align_features(feat_df, agg_prep, DBSCAN_NUM_FEATURES + DBSCAN_CAT_FEATURES)
    X_vec = _to_dense(agg_prep.transform(X_in))
    dist, idx = nn.kneighbors(X_vec)
    return int(cluster_ids[int(idx[0, 0])]), float(dist[0, 0]), used_metric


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

    st.subheader("Load Saved Artifacts or Train Models")
    if st.button("Reload Saved Artifacts", key="reload_artifacts_btn"):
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
    choice = st.selectbox("Select training/tuning script:", list(scripts.keys()), key="train_script_select")
    if st.button("Run Selected Script", key="run_selected_script_btn"):
        cmd, cwd = scripts[choice]
        run_script(cmd, cwd)


def page_predict_adr():
    st.header("3. Predict ADR (Regression)")
    available = {
        "XGBoost (Selected Best)": ("XGBoost", find_file([PROJECT_ROOT / "artifacts" / "regression_model.joblib"])),
        "Random Forest (Tuned)": ("RandomForest", find_file([PROJECT_ROOT / "artifacts" / "reg_rf_tuned.joblib"])),
        "Ridge / Linear Regression (Tuned)": ("LinearRegression", find_file([PROJECT_ROOT / "artifacts" / "reg_ridge_tuned.joblib"])),
    }
    available = {k: v for k, v in available.items() if v[1] is not None}

    if not available:
        st.warning(
            "Saved regression artifact not found (`artifacts/regression_model.joblib`). "
            "Run **Export Final Regression Pipeline** in page 2 first."
        )
        return

    model_label = st.selectbox("Selected Regression Model", list(available.keys()), key="reg_model_select")
    metric_key, reg_path = available[model_label]

    all_metrics = read_json([PROJECT_ROOT / "outputs" / "regression" / "all_test_metrics.json"]) or {}
    fallback_final = read_json([PROJECT_ROOT / "outputs" / "regression" / "final_test_metrics.json"])
    m = all_metrics.get(metric_key) or (fallback_final if metric_key == "XGBoost" else None)

    if m:
        st.info(
            f"Loaded Model: **{m['model']}** | "
            f"Test RMSE: €{m['test_RMSE']} | Test MAE: €{m['test_MAE']} | Test R²: {m['test_R2']}"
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

    model_label = st.selectbox("Selected Classification Model", list(available.keys()), key="clf_model_select")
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

    km_res_dirs = [
        PROJECT_ROOT / "outputs" / "clustering" / "results",
        PROJECT_ROOT / "src" / "clustering" / "outputs" / "clustering" / "results",
    ]
    km_plot_dirs = [
        PROJECT_ROOT / "outputs" / "clustering" / "plots",
        PROJECT_ROOT / "src" / "clustering" / "outputs" / "clustering" / "plots",
    ]
    db_dirs = [
        PROJECT_ROOT / "outputs" / "clustering" / "dbscan",
        PROJECT_ROOT / "src" / "clustering" / "dbscan" / "outputs" / "clustering" / "dbscan",
    ]
    agg_out_dirs = [
        PROJECT_ROOT / "outputs" / "clustering" / "agglomerative",
        PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "outputs" / "clustering",
        PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "outputs",
    ]
    agg_art_dirs = [
        PROJECT_ROOT / "src" / "clustering" / "agglomerative" / "artifacts" / "clustering",
        PROJECT_ROOT / "artifacts" / "clustering",
    ]

    km_model_path = find_file([d / "kmeans_model.pkl" for d in km_res_dirs])
    km_prep_path = find_file([d / "kmeans_preprocessor.pkl" for d in km_res_dirs])
    db_bundle_path = find_file([
        PROJECT_ROOT / "artifacts" / "clustering" / "dbscan_artifacts.joblib",
        PROJECT_ROOT / "src" / "clustering" / "dbscan" / "artifacts" / "clustering" / "dbscan_artifacts.joblib",
    ])
    agg_prep_path = find_file([d / "preprocessor.joblib" for d in agg_art_dirs])
    agg_labels_path = find_file([d / "agglomerative_labels.csv" for d in agg_out_dirs])
    agg_cfg = read_json([d / "agglomerative_config.json" for d in agg_art_dirs]) or {}

    # -------------------------------------------------------------------------
    # Interactive Cluster Assignment Across All 3 Algorithms
    # -------------------------------------------------------------------------
    st.subheader("Assign a New Booking to a Cluster (All 3 Algorithms)")
    feat_df = booking_form("clust_form", include_adr=True)

    if feat_df is not None:
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**K-Means**")
            if km_model_path and km_prep_path:
                try:
                    cid = predict_kmeans_booking(feat_df, km_model_path, km_prep_path)
                    st.metric("Assigned Segment", f"Cluster {cid}")
                    km_prof = read_csv([d / "kmeans_numerical_profiles.csv" for d in km_res_dirs])
                    if km_prof is not None and "Cluster" in km_prof.columns:
                        row = km_prof[km_prof["Cluster"] == cid]
                        if not row.empty:
                            st.caption(
                                f"Avg LeadTime: {row['LeadTime'].iloc[0]:.0f}d | "
                                f"Avg ADR: €{row['ADR'].iloc[0]:.1f} | "
                                f"Avg Nights: {row['TotalNights'].iloc[0]:.1f}"
                            )
                except Exception as exc:
                    st.error(f"K-Means error: {exc}")
            else:
                st.info("Run K-Means first to generate `kmeans_model.pkl` & `kmeans_preprocessor.pkl`.")

        with c2:
            st.markdown("**DBSCAN**")
            if db_bundle_path:
                try:
                    cid, dist, eps = predict_dbscan_booking(feat_df, db_bundle_path)
                    label = "Noise / Outlier (-1)" if cid == -1 else f"Cluster {cid}"
                    st.metric("Assigned Segment", label)
                    st.caption(f"Nearest core-point distance: {dist:.3f} (eps = {eps})")
                except Exception as exc:
                    st.error(f"DBSCAN error: {exc}")
            else:
                st.info("Run DBSCAN first to generate `dbscan_artifacts.joblib`.")

        with c3:
            st.markdown("**Agglomerative Hierarchical**")
            if agg_prep_path and agg_labels_path:
                try:
                    cid, dist, used_metric = predict_agglomerative_booking(
                        feat_df,
                        agg_prep_path,
                        agg_labels_path,
                        metric=str(agg_cfg.get("metric", "euclidean")),
                    )
                    st.metric("Assigned Segment", f"Cluster {cid}")
                    st.caption(f"Nearest cluster centroid ({used_metric} dist: {dist:.3f})")
                except Exception as exc:
                    st.error(f"Agglomerative error: {exc}")
            else:
                st.info("Run Agglomerative first to generate `preprocessor.joblib` & `agglomerative_labels.csv`.")

    st.divider()

    # -------------------------------------------------------------------------
    # Inspect Saved Clustering Results, Plots & Profiles
    # -------------------------------------------------------------------------
    st.subheader("Inspect Clustering Results & Profiles")
    algo = st.selectbox(
        "Choose Clustering Algorithm to Inspect",
        ["K-Means", "DBSCAN", "Agglomerative"],
        key="clust_inspect_select",
    )

    if algo == "K-Means":
        comp = read_csv([d / "kmeans_baseline_vs_tuned.csv" for d in km_res_dirs])
        prof = read_csv([d / "kmeans_numerical_profiles.csv" for d in km_res_dirs])
        pca_img = find_file([d / "kmeans_pca_clusters.png" for d in km_plot_dirs])
        if comp is not None:
            st.write("**Baseline vs. Tuned K-Means**")
            st.dataframe(comp.round(4), hide_index=True)
        if pca_img:
            st.image(str(pca_img), caption="K-Means 2D PCA Visualization")
        if prof is not None:
            st.write("**Cluster Profiles**")
            st.dataframe(prof, hide_index=True)
        if comp is None and pca_img is None:
            st.info("K-Means outputs not generated yet.")
        if st.button("Run K-Means Script", key="run_kmeans_btn"):
            run_script([sys.executable, "-m", "src.clustering.kmeans.kmeans"], PROJECT_ROOT)

    elif algo == "DBSCAN":
        comp = read_csv([d / "dbscan_baseline_vs_tuned.csv" for d in db_dirs])
        prof = read_csv([d / "dbscan_cluster_profiles.csv" for d in db_dirs])
        pca_img = find_file([d / "dbscan_pca_2d.png" for d in db_dirs])
        if comp is not None:
            st.write("**Baseline vs. Tuned DBSCAN**")
            st.dataframe(comp.round(4), hide_index=True)
        if pca_img:
            st.image(str(pca_img), caption="DBSCAN 2D PCA Visualization")
        if prof is not None:
            st.write("**Cluster Profiles (-1 = Noise)**")
            st.dataframe(prof, hide_index=True)
        if st.button("Run DBSCAN Script", key="run_dbscan_btn"):
            run_script([sys.executable, "-m", "src.clustering.dbscan.dbscan_model"], PROJECT_ROOT)

    else:
        comp = read_csv([d / "agglomerative_baseline_vs_optimized.csv" for d in agg_out_dirs])
        prof = read_csv([d / "agglomerative_profile_numeric.csv" for d in agg_out_dirs])
        pca_img = find_file([d / "agglomerative_pca.png" for d in agg_out_dirs])
        dend_img = find_file([d / "agglomerative_dendrogram.png" for d in agg_out_dirs])
        if comp is not None:
            st.write("**Baseline vs. Optimized Agglomerative**")
            st.dataframe(comp.round(4), hide_index=True)
        c1, c2 = st.columns(2)
        if pca_img:
            c1.image(str(pca_img), caption="Agglomerative 2D PCA")
        if dend_img:
            c2.image(str(dend_img), caption="Dendrogram")
        if prof is not None:
            st.write("**Cluster Profiles**")
            st.dataframe(prof, hide_index=True)
        if st.button("Run Agglomerative Pipeline", key="run_agg_btn"):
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