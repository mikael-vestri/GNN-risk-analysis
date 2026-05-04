"""
preprocessing.py
----------------
Modular preprocessing pipeline for the IEEE-CIS Fraud Detection dataset.

Each function has a single, well-defined responsibility so that they can be
composed freely and tested in isolation.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── Constants ────────────────────────────────────────────────────────────────

# Sentinel value used to flag missing numerics — tree-based models can learn
# this signal directly, unlike mean/median imputation which hides the absence.
NUMERIC_MISSING_SENTINEL = -999

# Columns that are pure identifiers and carry no predictive signal.
ID_COLUMNS = ["TransactionID"]

# Threshold above which a column is considered too sparse to be useful.
MAX_MISSING_RATE = 0.90

# Binary flag columns that should be mapped to numeric values.
M_COLUMNS = [f"M{i}" for i in range(1, 10)]
M_MAP = {"T": 1, "F": 0}  # 'unknown' (after fill) will map to -1


# ── Step 1.1 — Load raw datasets ─────────────────────────────────────────────

def load_raw_data(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the raw transaction and identity CSV files from disk.

    Returns
    -------
    df_transaction : pd.DataFrame
    df_identity    : pd.DataFrame
    """
    data_dir = Path(data_dir)
    print("Loading train_transaction.csv …")
    df_transaction = pd.read_csv(data_dir / "train_transaction.csv")
    print(f"  → {df_transaction.shape[0]:,} rows × {df_transaction.shape[1]} cols")

    print("Loading train_identity.csv …")
    df_identity = pd.read_csv(data_dir / "train_identity.csv")
    print(f"  → {df_identity.shape[0]:,} rows × {df_identity.shape[1]} cols")

    return df_transaction, df_identity


# ── Step 1.2 — Merge tables ───────────────────────────────────────────────────

def merge_tables(df_transaction: pd.DataFrame,
                 df_identity: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join identity onto transaction on TransactionID.

    A left join keeps every transaction row regardless of whether identity
    information was captured, which is the correct behaviour since many
    legitimate transactions have no associated device record.
    """
    print("Merging transaction + identity (left join on TransactionID) …")
    df = df_transaction.merge(df_identity, on="TransactionID", how="left")
    print(f"  → merged shape: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ── Step 1.3 — Drop useless columns ──────────────────────────────────────────

def drop_useless_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove columns that cannot contribute to the model:
      1. Pure identifier columns (TransactionID).
      2. Columns where more than MAX_MISSING_RATE of values are null —
         these are too sparse to carry a reliable signal.
      3. Constant columns (zero variance) — they add no information.
    """
    initial_cols = df.shape[1]

    # 1. Drop identifier columns that happen to still be present
    id_cols_present = [c for c in ID_COLUMNS if c in df.columns]
    df = df.drop(columns=id_cols_present)
    print(f"  Dropped {len(id_cols_present)} ID column(s): {id_cols_present}")

    # 2. Drop high-missing columns (computed BEFORE imputation)
    missing_rate = df.isnull().mean()
    high_missing = missing_rate[missing_rate > MAX_MISSING_RATE].index.tolist()
    df = df.drop(columns=high_missing)
    print(f"  Dropped {len(high_missing)} column(s) with >{MAX_MISSING_RATE*100:.0f}% missing")

    # 3. Drop zero-variance columns (single unique value, ignoring NaN)
    nunique = df.nunique(dropna=True)
    zero_var = nunique[nunique <= 1].index.tolist()
    df = df.drop(columns=zero_var)
    print(f"  Dropped {len(zero_var)} constant column(s): {zero_var}")

    print(f"  Columns: {initial_cols} → {df.shape[1]} (removed {initial_cols - df.shape[1]} total)")
    return df


# ── Step 1.4 — Handle missing values ─────────────────────────────────────────

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute remaining missing values using a strategy that preserves the
    'missingness' signal rather than hiding it:
      - Numeric columns  → filled with NUMERIC_MISSING_SENTINEL (-999).
      - Categorical cols → filled with the string 'unknown'.

    This approach is well-suited for gradient-boosted tree models (XGBoost,
    LightGBM) which can learn from the sentinel value directly.
    """
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()

    # Exclude the target column from imputation
    if "isFraud" in num_cols:
        num_cols.remove("isFraud")

    missing_before = df.isnull().sum().sum()

    df[num_cols] = df[num_cols].fillna(NUMERIC_MISSING_SENTINEL)
    df[cat_cols] = df[cat_cols].fillna("unknown")

    missing_after = df.isnull().sum().sum()
    print(f"  Missing values: {missing_before:,} → {missing_after:,}")
    return df


# ── Step 1.5 — Encode categorical features ───────────────────────────────────

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features into numeric representations compatible with
    tree-based models:

      - M1–M9 (T / F / unknown): mapped to 1 / 0 / -1.
        These are binary flags so an ordinal mapping is semantically correct.

      - All remaining object columns: frequency-based label encoding.
        Categories are ranked by their occurrence count (most frequent = 0).
        This avoids the dimensionality explosion of one-hot encoding while
        giving the model a meaningful ordinal proxy for category frequency.
    """
    # Encode M-flag columns
    m_cols_present = [c for c in M_COLUMNS if c in df.columns]
    for col in m_cols_present:
        df[col] = df[col].map(M_MAP).fillna(-1).astype(int)
    print(f"  Encoded {len(m_cols_present)} M-flag column(s): {m_cols_present}")

    # Frequency-based label encoding for remaining categoricals
    remaining_cat = df.select_dtypes(include="object").columns.tolist()
    for col in remaining_cat:
        freq_order = df[col].value_counts().index  # most frequent first
        mapping = {val: idx for idx, val in enumerate(freq_order)}
        df[col] = df[col].map(mapping).fillna(-1).astype(int)

    print(f"  Frequency-encoded {len(remaining_cat)} categorical column(s)")
    return df


# ── Step 1.6 — Save processed data ───────────────────────────────────────────

def save_processed(df: pd.DataFrame, output_path: str | Path) -> None:
    """
    Persist the fully preprocessed dataframe to disk as a CSV file.
    The index is excluded to keep the file clean.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved → {output_path}  ({output_path.stat().st_size / 1e6:.1f} MB)")


# ── Master pipeline function ──────────────────────────────────────────────────

def run_preprocessing_pipeline(data_dir: str | Path,
                                output_path: str | Path) -> pd.DataFrame:
    """
    Execute all preprocessing steps in sequence and return the final dataframe.

    Parameters
    ----------
    data_dir    : directory containing the raw CSV files.
    output_path : destination path for the processed CSV.
    """
    print("=" * 55)
    print("STEP 1 — Data Loading & Preprocessing")
    print("=" * 55)

    print("\n[1/5] Loading raw data …")
    df_transaction, df_identity = load_raw_data(data_dir)

    print("\n[2/5] Merging tables …")
    df = merge_tables(df_transaction, df_identity)

    print("\n[3/5] Dropping useless columns …")
    df = drop_useless_columns(df)

    print("\n[4/5] Handling missing values …")
    df = handle_missing_values(df)

    print("\n[5/5] Encoding categorical features …")
    df = encode_categoricals(df)

    print("\n[6/6] Saving processed dataset …")
    save_processed(df, output_path)

    print("\n" + "=" * 55)
    print(f"Preprocessing complete. Final shape: {df.shape}")
    print("=" * 55)
    return df
