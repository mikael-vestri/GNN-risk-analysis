# IEEE-CIS Fraud Detection — End-to-End ML Project

> Binary classification of financial transactions as fraudulent or legitimate, based on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset.

---

## Project Overview

This project develops a full Machine Learning pipeline for fraud detection, starting from raw transactional data all the way to a production-ready model. The approach is progressive:

1. **Baseline pipeline** — traditional ML with preprocessing and feature engineering
2. **Model optimization** — feature selection, hyperparameter tuning
3. **Graph modeling (future)** — Graph Neural Networks to capture relationships between entities (cards, devices, users)

The dataset contains two tables:
- `train_transaction.csv` — transactional features (amount, product, card info, time, V-features)
- `train_identity.csv` — device and identity features (browser, OS, device type)

Both are joined via `TransactionID`.

---

## Project Structure

```
ieee-fraud-detection/
│
├── data/
│   ├── raw/                        # Original CSV files from Kaggle (not versioned)
│   └── processed/                  # Preprocessed datasets (generated, not versioned)
│
├── models/                         # Trained model files (generated, not versioned)
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── xgboost.json
│
├── notebooks/
│   ├── 01_preprocessing.ipynb      # Step 1 — Data loading & preprocessing
│   ├── 02_feature_engineering.ipynb # Step 2 — Feature engineering
│   ├── 03_train_test_split.ipynb   # Step 3 — Time-based train/val split
│   ├── 04_baseline_model.ipynb     # Step 4 — Model training & comparison
│   ├── 05_evaluation.ipynb
│   ├── 06_feature_importance.ipynb
│   └── 07_feature_selection.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── preprocessing.py        # Data loading, cleaning, encoding
│   │   ├── feature_engineering.py  # Feature creation (temporal, aggregations)
│   │   └── splitting.py            # Time-based train/val split
│   └── models/
│       ├── __init__.py
│       └── trainer.py              # Model builders, training loop, evaluation
│
├── EDA.ipynb                       # Exploratory Data Analysis (completed)
├── requirements.txt
└── README.md
```

---

## Roadmap

| Step | Description | Status |
|------|-------------|--------|
| EDA  | Exploratory Data Analysis | ✅ Done |
| 1 | Data Loading & Preprocessing | ✅ Done |
| 2 | Feature Engineering | ✅ Done |
| 3 | Train/Test Split (time-based) | ✅ Done |
| 4 | Baseline Model (LR → RF → XGBoost) | 🔄 In progress |
| 5 | Evaluation (AUC, F1, Precision/Recall) | ⏳ Pending |
| 6 | Feature Importance Analysis | ⏳ Pending |
| 7 | Feature Selection + Hyperparameter Tuning + Retraining | ⏳ Pending |
| 8 | Pipeline Refactoring | ⏳ Pending |
| 9 | Graph Data Preparation (GNN future work) | ⏳ Pending |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ieee-fraud-detection.git
cd ieee-fraud-detection
```

### 2. Download the dataset

Download the data from [Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data) and place the following files in the project root:

```
data/raw/train_transaction.csv
data/raw/train_identity.csv
data/raw/test_transaction.csv
data/raw/test_identity.csv
data/raw/sample_submission.csv
```

### 3. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the notebooks in order

```bash
jupyter notebook
```

Open the notebooks inside the `notebooks/` folder and run them sequentially — `01_preprocessing.ipynb` first, then `02`, `03`, and so on.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Missing numeric → `-999` sentinel | Lets tree-based models learn the *absence* of a value as a signal |
| Missing categorical → `"unknown"` | Preserves the missingness pattern without distorting distributions |
| Frequency-based label encoding | Avoids one-hot explosion on high-cardinality columns; meaningful for trees |
| Time-based train/val split | Prevents data leakage — future transactions must not inform past predictions |
| Left join on identity table | Every transaction is kept; identity data is optional context |
| LR `class_weight="balanced"` | Automatically adjusts loss weights inversely proportional to class frequency |
| RF `class_weight="balanced_subsample"` | Recomputes weights per bootstrap sample — more robust for imbalanced data |
| XGBoost `scale_pos_weight` | Upweights fraud class by `n_neg / n_pos` (~27.6×) to compensate imbalance |
| Progressive model complexity | LR → RF → XGBoost allows measuring the value each complexity level adds |

---

## Evaluation Metrics

Given the strong class imbalance (~3.5% fraud rate), accuracy alone is meaningless. The project focuses on:

- **ROC-AUC** — primary competition metric
- **Precision / Recall** — to understand the fraud capture vs. false alarm trade-off
- **F1-score** — harmonic mean, useful for imbalanced datasets

---

## Requirements

See [`requirements.txt`](requirements.txt) for the full list of dependencies.

Main libraries used:

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `scikit-learn` | Preprocessing, metrics, baseline models |
| `xgboost` | Primary classification model |
| `lightgbm` | Alternative gradient boosting |
| `matplotlib` / `seaborn` | Visualization |
| `jupyter` | Interactive notebooks |

---

## Notes

- The EDA phase is complete and documented in `EDA.ipynb`
- All code comments are written in **English**
- The pipeline is designed to be modular and production-ready
