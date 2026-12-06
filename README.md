# End-to-End Machine Learning Project — Hotel Booking Demand

An end-to-end machine learning pipeline built on the Hotel Booking Demand dataset, covering shared data cleaning, feature engineering, exploratory data analysis (EDA), and three modeling tracks: **Classification** (cancellation prediction), **Regression** (ADR pricing), and **Clustering** (guest segmentation).

---

## Project Roadmap

- [x] Shared Base Preprocessing & Feature Engineering (`src/base_preprocessor.py`)
- [x] Automated Exploratory Data Analysis & Visual Diagnostics (`src/eda.py`)
- [ ] **Classification:** Predict booking cancellations (`IsCanceled`)
- [ ] **Regression:** Predict Average Daily Rate (`ADR`)
- [ ] **Clustering:** Unsupervised guest & booking segmentation

---

## Repository Structure

```text
End-to-End-ML-project/
├── src/
│   ├── base_preprocessor.py   # Shared cleaning, feature engineering & sklearn pipeline
│   └── eda.py                 # Automated EDA diagnostics and plot generation
├── outputs/
│   └── eda_plots/             # Saved EDA visualizations used in reports & slides
├── archive/                   # Earlier team preprocessing & exploration drafts
├── .gitignore
└── README.md
```

---

## Shared Preprocessing & Feature Engineering

All modeling tracks pull from `src/base_preprocessor.py` to keep data handling consistent and leak-free:

- **Cleaning & Validation:** Deduplicated and validated to **79,163 bookings** across **38 features** (25 numeric, 13 categorical).
- **Engineered Features:** `TotalNights`, `TotalGuests`, `HasAgent`, `HasCompany`, `PrevCancelRatio`, and cyclical seasonality encodings (`ArrivalMonthSin`, `ArrivalMonthCos`).
- **Outlier Control:** Optional dynamic IQR filtering on `ADR` (`≤ 196.20`) removes extreme recording errors (including the `5400` outlier) without losing core data.
- **High-Cardinality Encoding:** `OneHotEncoder(max_categories=20)` prevents sparsity across high-cardinality columns (`Country`: 166, `Agent`: 224, `Company`: 204 unique values).
- **Zero Target Leakage:** Post-booking columns (`ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`) are strictly excluded from all predictive feature lists.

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

## Getting Started

### 1. Run Preprocessing & EDA
```bash
python src/base_preprocessor.py
python src/eda.py
```

### 2. Import the Shared Pipeline in Modeling Scripts
```python
from base_preprocessor import (
    load_and_clean_base,
    add_base_features,
    build_preprocessor,
    CLF_NUM_FEATURES,
    CLF_CAT_FEATURES,
)

df = add_base_features(load_and_clean_base())
```