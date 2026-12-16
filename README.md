# End-to-End Machine Learning Project — City Hotel Booking Demand (H2)

An end-to-end machine learning pipeline and interactive **Streamlit** application built on the **City Hotel (`H2.csv`)** booking demand dataset for **CSE382**. The project covers shared leak-free preprocessing, automated EDA, supervised **Classification** (cancellation prediction), supervised **Regression** (ADR pricing), **Dimensionality Reduction** (PCA & LDA), unsupervised **Clustering** (guest segmentation), and live model inference.

- **Repository:** `https://github.com/kiroosamy/End-to-End-ML-project`
- **Submitted Commit SHA:** `<paste output of git rev-parse HEAD after final push>`

---

## Project Roadmap

- [x] Shared Base Preprocessing & Feature Engineering (`src/base_preprocessor.py`)
- [x] Automated Exploratory Data Analysis & Visual Diagnostics (`src/eda.py`)
- [x] **Classification:** Predict booking cancellations (`IsCanceled`) — Logistic Regression, Random Forest, Decision Tree + PCA/LDA
- [x] **Regression:** Predict Average Daily Rate (`ADR`) — Ridge/Linear Regression, Random Forest, XGBoost
- [x] **Clustering:** Unsupervised guest segmentation — K-Means, DBSCAN, Agglomerative Hierarchical
- [x] **Interactive GUI:** 5-page Streamlit web app (`app.py`) with live predictions, cluster assignment, and in-app script execution

---

## Repository Structure

```text
End-to-End-ML-project/
├── app.py                                      # Interactive 5-page Streamlit GUI
├── requirements.txt                            # Python dependencies
├── data/
│   └── H2.csv                                  # City Hotel dataset (place locally if ignored)
├── src/
│   ├── base_preprocessor.py                    # Shared cleaning, feature engineering & sklearn pipeline
│   ├── eda.py                                  # Automated EDA diagnostics and plot generation
│   ├── model_runs.csv                          # Saved classification comparison metrics
│   ├── classification/
│   │   ├── classification.py                   # Tuned Logistic Regression & Random Forest pipelines
│   │   └── train_decision_tree.py              # Tuned Decision Tree + PCA & LDA comparison
│   ├── regression/
│   │   ├── reg_common.py                       # Shared booking-time split & preprocessing for ADR
│   │   ├── linear_reg/reg_linear.py            # Ridge / Linear Regression tuning
│   │   ├── rf_reg/reg_random_forest.py         # Random Forest Regressor tuning
│   │   └── xgboost_reg/
│   │       ├── reg_xgboost.py                  # XGBoost Regressor hyperparameter tuning
│   │       └── reg_final.py                    # Final XGBoost training & artifact export
│   └── clustering/
│       ├── kmeans/
│       │   ├── kmeans.py                       # K-Means tuning, PCA plot & profiling
│       │   └── Kmeans-predict-booking.py       # Single-booking K-Means inference script
│       ├── dbscan/
│       │   └── dbscan_model.py                 # PCA + DBSCAN tuning, core-point assignment & profiling
│       └── agglomerative/
│           └── src/
│               ├── base_preprocessor.py        # Clustering feature preprocessing
│               ├── agglomerative.py            # Linkage / metric grid search
│               └── agglomerative_final.py      # Final Agglomerative fit, dendrogram & profiling
├── outputs/                                    # Generated plots, CSV tables & JSON metrics (gitignored locally)
│   └── eda_plots/                              # EDA visualizations
├── artifacts/                                  # Serialized .joblib / .pkl model pipelines (gitignored locally)
├── archive/                                    # Earlier team exploration & preprocessing drafts
├── .gitignore
└── README.md
```

---

## Shared Preprocessing & Feature Engineering

All modeling tracks build on `src/base_preprocessor.py` to keep data handling consistent and leak-free:

- **Cleaning & Validation:** Deduplicated and validated to **79,163 bookings** across **38 features** (25 numeric, 13 categorical).
- **Engineered Features:** `TotalNights`, `TotalGuests`, `HasAgent`, `HasCompany`, `PrevCancelRatio`, and cyclical seasonality encodings (`ArrivalMonthSin`, `ArrivalMonthCos`).
- **Outlier Control:** Dynamic IQR filtering on `ADR` (`≤ 196.20`) removes extreme recording errors (including the `5400` outlier) without losing core data.
- **High-Cardinality & Unseen-Category Handling:** `OneHotEncoder(max_categories=20, handle_unknown="ignore")` prevents feature explosion across high-cardinality columns (`Country`: 166, `Agent`: 224, `Company`: 204 unique values) and allows the GUI to safely score unseen custom inputs.
- **Zero Target Leakage:** Post-booking/outcome columns (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`) are strictly excluded from all predictive pipelines.

---

## Key EDA Findings

- **Balanced Classification Target:** `IsCanceled` is **58.21% Not Canceled** (46,084) vs. **41.79% Canceled** (33,079) — no synthetic oversampling required.
- **ADR Skewness Fix:** Dynamic IQR capping (`≤ 196.20`) drops only **2.6%** of rows (2,070) and reduces `ADR` skewness from **23.54** down to **0.17**.
- **Top Cancellation Signals:** `DepositType` (`Non Refund` cancels at **99.8%** vs. **30.5%** for `No Deposit`), `LeadTime` (`r = 0.309`), `PrevCancelRatio` (`r = 0.301`), and `TotalOfSpecialRequests` (`r = -0.294`).
- **Top Pricing Signals (`ADR`):** `TotalGuests` (`r = 0.386`), `Children` (`r = 0.313`), and `ArrivalMonthCos` (`r = -0.261`).

### Visual Diagnostics

| Target Distribution | ADR Before vs. After IQR Cleaning |
| :---: | :---: |
| ![Cancellation Distribution](outputs/eda_plots/01_target_is_canceled.png) | ![ADR Distribution](outputs/eda_plots/02_target_adr_distribution.png) |

| Cancellation Rate by Category | Numeric Features vs. Cancellation |
| :---: | :---: |
| ![Cancellation by Categories](outputs/eda_plots/03_cancellation_by_categories.png) | ![Numeric vs Cancellation](outputs/eda_plots/04_numeric_vs_cancellation.png) |

<details>
<summary><b>View Correlation Heatmap (Top Numeric Features)</b></summary>
<br>
<img src="outputs/eda_plots/05_correlation_heatmap.png" alt="Correlation Heatmap" width="750">
</details>

---

## Modeling Tracks & Results

### 1. Classification (`IsCanceled`)
Trained and tuned three supervised classifiers with stratified train/test splitting and cross-validation, alongside a **PCA** and **LDA** dimensionality-reduction comparison on the Decision Tree track.

#### Core Classification Benchmarks (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Base) | 0.8199 | 0.8343 | 0.7099 | 0.7671 | 0.9060 | 0.8924 | 0.8998 |
| Logistic Regression (Tuned, `C=10`) | 0.8197 | 0.8337 | 0.7102 | 0.7671 | 0.9061 | 0.8924 | 0.8998 |
| Random Forest (Base) | 0.8382 | 0.8996 | 0.6897 | 0.7808 | 0.9340 | 0.9211 | 0.9289 |
| **Random Forest (Tuned, `depth=20, n=200`)** | **0.8754** | **0.8916** | **0.7990** | **0.8427** | **0.9542** | **0.9447** | **0.9506** |
| Decision Tree (Base) | 0.8329 | 0.8007 | 0.7990 | 0.7998 | 0.8310 | 0.7320 | 0.8180 |
| Decision Tree (Tuned) | 0.8324 | 0.8180 | 0.7704 | 0.7935 | 0.9036 | 0.8928 | 0.8974 |

- **Selected Best Classifier:** **Tuned Random Forest** (`max_depth=20`, `n_estimators=200`), achieving **0.9542 ROC-AUC** and **0.8427 F1** on the held-out test set while improving Recall by **+10.9 percentage points** over the baseline RF (`0.6897` → `0.7990`).
- **Overfitting Control on Decision Tree:** Pruning/tuning eliminated severe overfitting on the baseline tree (Train F1 dropped from `0.9865` → `0.8002`) while boosting Test ROC-AUC by **+0.0726** (`0.8310` → `0.9036`) and PR-AUC by **+0.1608** (`0.7320` → `0.8928`).

#### Dimensionality Reduction Comparison (Decision Tree Track)

| Representation | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test PR-AUC | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Features (Tuned DT)** | **0.8324** | 0.8180 | 0.7704 | **0.7935** | **0.9036** | **0.8928** | **1.60** |
| Tuned DT + PCA | 0.8141 | 0.7785 | **0.7760** | 0.7772 | 0.8826 | 0.8767 | 2.96 |
| Tuned DT + LDA | 0.8175 | **0.8213** | 0.7199 | 0.7673 | 0.8748 | 0.8623 | 2.08 |

- **Takeaway:** Retaining the original booking-time features outperforms both PCA (`-0.0210` ROC-AUC) and LDA (`-0.0288` ROC-AUC) and trains faster, since axis-aligned tree splits lose discriminative power and interpretability after linear projection (and binary LDA compresses the feature space into a single component).

---

### 2. Regression (`ADR`)
Evaluated regularized linear models and tree ensembles using booking-time features (no post-booking leakage):

| Model | Best Tuning CV RMSE | Test RMSE | Test MAE | Test R² |
| :--- | :---: | :---: | :---: | :---: |
| Linear / Ridge Regression (Tuned) | €23.429 | — | — | — |
| Random Forest (Tuned) | *Run `reg_random_forest.py`* | — | — | — |
| **XGBoost (Selected Best)** | **€18.365** | **€18.305** | **€11.742** | **0.788** |

> **Note on Future Arrival Years:** Tree-based regressors (XGBoost / Random Forest) partition along historical training splits (`2015–2017`) rather than extrapolating temporal inflation trends linearly. Inputs with future years (e.g., `2028`) are accepted cleanly and fall into the latest trained year partition.

---

### 3. Clustering (Guest & Booking Segmentation)
All three clustering algorithms exclude `IsCanceled` during fitting and support **live new-booking segment assignment** inside the Streamlit GUI:

| Algorithm | Tuning Focus | Live Assignment Strategy in `app.py` |
| :--- | :--- | :--- |
| **K-Means** | Optimal `k` via Silhouette & Inertia | Native `.predict()` via `kmeans_preprocessor.pkl` |
| **DBSCAN** | PCA + `eps` / `min_samples` search | Nearest fitted core point (`distance ≤ eps` → cluster; `> eps` → `-1` Noise) |
| **Agglomerative** | Linkage, distance metric & `k` grid search | Nearest cluster centroid in preprocessed space using saved metric |

---

## Interactive Streamlit Application (`app.py`)

The GUI exposes the full end-to-end pipeline across 5 pages:

1. **Dataset & EDA:** Raw vs. cleaned KPIs, sample records, summary statistics, and saved EDA figures.
2. **Models, Tuning & Artifacts:** Classification/regression benchmark tables, ROC curves, confusion matrix, artifact cache reload, and an in-app script runner with live UTF-8 console streaming.
3. **Predict ADR (Regression):** Unrestricted numeric/year and free-text categorical form predicting nightly ADR (€/night) with model selection across exported regression artifacts.
4. **Predict Cancellation (Classification):** Switch between Tuned Random Forest, Logistic Regression, and Decision Tree to predict cancellation class and probability.
5. **Clustering Analysis:** Assign any custom booking simultaneously across **K-Means**, **DBSCAN**, and **Agglomerative**, and inspect baseline vs. tuned metrics, PCA projections, dendrograms, and cluster profiles.

---

## Setup & Reproduction Guide

### 1. Environment Setup
Create and activate a dedicated Conda environment (tested with **Python 3.11+ / `ml_env`** and **scikit-learn 1.9.1**):

```bash
conda create -n ml_env python=3.11 -y
conda activate ml_env
pip install -r requirements.txt
```

### 2. Run Preprocessing & EDA
```bash
python -m src.base_preprocessor
python -m src.eda
```

### 3. Train Models & Generate Local Artifacts
Trained `.pkl` and `.joblib` artifacts are excluded from Git via `.gitignore`. Generate them locally before launching the app (or trigger them directly from Page 2 and Page 5 inside the GUI):

```bash
# Classification
python -m src.classification.classification
python -m src.classification.train_decision_tree

# Regression (Tuning + Final XGBoost Export)
python -m src.regression.linear_reg.reg_linear
python -m src.regression.rf_reg.reg_random_forest
python -m src.regression.xgboost_reg.reg_xgboost
python -m src.regression.xgboost_reg.reg_final

# Clustering
python -m src.clustering.kmeans.kmeans
python -m src.clustering.dbscan.dbscan_model
python src/clustering/agglomerative/src/agglomerative.py
python src/clustering/agglomerative/src/agglomerative_final.py
```

### 4. Launch the Streamlit GUI
```bash
streamlit run app.py
```

---

## Team & Contributions

| Member | Assigned Track / Responsibilities |
| :--- | :--- |
| `<Name 1>` | Shared Preprocessing, EDA, Classification & Streamlit GUI |
| `<Name 2>` | Regression Pipeline & Hyperparameter Tuning |
| `<Name 3>` | Clustering (K-Means / DBSCAN / Agglomerative) |
| `<Name 4>` | Decision Tree, PCA/LDA & Report |