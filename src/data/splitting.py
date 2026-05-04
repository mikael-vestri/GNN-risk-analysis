"""
splitting.py
------------
Time-based train/validation split for the IEEE-CIS Fraud Detection dataset.

A random split would cause data leakage: the model would see future transaction
patterns during training and perform artificially well. Since fraud detection
models are always deployed to predict future transactions, the split must
respect the chronological order of TransactionDT.

Strategy: use the 80th percentile of the 'day' feature as the cutoff point.
  - Rows up to (and including) the cutoff day  → training set
  - Rows after the cutoff day                  → validation set
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# Column used to determine the chronological order of transactions.
TIME_COL = "day"

# Fraction of time used for training (the rest goes to validation).
TRAIN_TIME_RATIO = 0.80

# Target column name.
TARGET_COL = "isFraud"


# ── Core split function ───────────────────────────────────────────────────────

def time_based_split(
    df: pd.DataFrame,
    time_col: str = TIME_COL,
    train_ratio: float = TRAIN_TIME_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the dataset into train and validation sets based on time.

    Parameters
    ----------
    df          : full featured dataframe (output of Step 2)
    time_col    : column representing time (default: 'day')
    train_ratio : quantile used as the cutoff point (default: 0.80)

    Returns
    -------
    X_train, X_val, y_train, y_val
    """
    cutoff_day = df[time_col].quantile(train_ratio)
    print(f"  Time range : day {df[time_col].min():.0f} → day {df[time_col].max():.0f}")
    print(f"  Cutoff day : {cutoff_day:.0f}  (80th percentile of '{time_col}')")

    train_mask = df[time_col] <= cutoff_day
    val_mask   = df[time_col] >  cutoff_day

    train_df = df[train_mask].copy()
    val_df   = df[val_mask].copy()

    y_train = train_df.pop(TARGET_COL)
    y_val   = val_df.pop(TARGET_COL)

    X_train = train_df
    X_val   = val_df

    return X_train, X_val, y_train, y_val


# ── Save splits ───────────────────────────────────────────────────────────────

def save_splits(
    X_train: pd.DataFrame,
    X_val:   pd.DataFrame,
    y_train: pd.Series,
    y_val:   pd.Series,
    output_dir: str | Path,
) -> None:
    """
    Persist the four split dataframes to CSV files in output_dir.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "X_train": X_train,
        "X_val":   X_val,
        "y_train": y_train,
        "y_val":   y_val,
    }

    for name, data in splits.items():
        path = output_dir / f"{name}.csv"
        data.to_csv(path, index=False)
        size_mb = path.stat().st_size / 1e6
        print(f"  Saved {name:8s} → {path.name}  ({size_mb:.1f} MB)")


# ── Sanity check: print split statistics ─────────────────────────────────────

def print_split_stats(
    X_train: pd.DataFrame,
    X_val:   pd.DataFrame,
    y_train: pd.Series,
    y_val:   pd.Series,
) -> None:
    """
    Display shape and class distribution for each split to verify integrity.
    """
    print(f"\n{'':5s}{'Split':10s} {'Rows':>10s} {'Cols':>6s} {'Fraud #':>10s} {'Fraud %':>8s}")
    print("  " + "-" * 50)
    for name, X, y in [("Train", X_train, y_train), ("Validation", X_val, y_val)]:
        n_fraud = y.sum()
        pct     = y.mean() * 100
        print(f"  {name:10s} {len(X):>10,} {X.shape[1]:>6}  {n_fraud:>10,} {pct:>7.2f}%")


# ── Visualization ─────────────────────────────────────────────────────────────

def plot_split(
    X_train: pd.DataFrame,
    X_val:   pd.DataFrame,
    y_train: pd.Series,
    y_val:   pd.Series,
    time_col: str = TIME_COL,
) -> None:
    """
    Plot daily transaction volume and fraud rate for train and validation sets,
    with a vertical line marking the cutoff boundary.
    """
    cutoff = X_train[time_col].max()

    train_plot = X_train[[time_col]].copy()
    train_plot["isFraud"] = y_train.values
    val_plot = X_val[[time_col]].copy()
    val_plot["isFraud"] = y_val.values

    daily_train = train_plot.groupby(time_col).agg(
        tx_count=("isFraud", "count"),
        fraud_rate=("isFraud", "mean")
    )
    daily_val = val_plot.groupby(time_col).agg(
        tx_count=("isFraud", "count"),
        fraud_rate=("isFraud", "mean")
    )

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    # Transaction volume
    axes[0].bar(daily_train.index, daily_train["tx_count"],
                color="steelblue", label="Train", edgecolor="none", width=1)
    axes[0].bar(daily_val.index, daily_val["tx_count"],
                color="tomato", label="Validation", edgecolor="none", width=1)
    axes[0].axvline(cutoff, color="black", linestyle="--", linewidth=1.5,
                    label=f"Cutoff (day {cutoff:.0f})")
    axes[0].set_ylabel("Transactions / Day")
    axes[0].set_title("Daily Transaction Volume — Train vs Validation")
    axes[0].legend()

    # Fraud rate
    axes[1].plot(daily_train.index, daily_train["fraud_rate"] * 100,
                 color="steelblue", linewidth=1, label="Train")
    axes[1].plot(daily_val.index, daily_val["fraud_rate"] * 100,
                 color="tomato", linewidth=1, label="Validation")
    axes[1].axvline(cutoff, color="black", linestyle="--", linewidth=1.5,
                    label=f"Cutoff (day {cutoff:.0f})")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].set_xlabel("Day")
    axes[1].set_title("Daily Fraud Rate — Train vs Validation")
    axes[1].legend()

    plt.suptitle("Step 3 — Time-Based Train/Validation Split", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ── Master pipeline function ──────────────────────────────────────────────────

def run_split_pipeline(input_path: str | Path,
                       output_dir: str | Path) -> tuple:
    """
    Load the featured dataset, perform time-based split, save and validate.

    Parameters
    ----------
    input_path : path to train_featured.csv (output of Step 2)
    output_dir : directory where the four split CSVs will be saved

    Returns
    -------
    X_train, X_val, y_train, y_val
    """
    print("=" * 55)
    print("STEP 3 — Train/Validation Split")
    print("=" * 55)

    print(f"\n[0] Loading featured data …")
    df = pd.read_csv(input_path)
    df = df.copy()
    print(f"  → {df.shape[0]:,} rows × {df.shape[1]} cols")

    print("\n[1] Performing time-based split …")
    X_train, X_val, y_train, y_val = time_based_split(df)

    print("\n[2] Split statistics:")
    print_split_stats(X_train, X_val, y_train, y_val)

    print("\n[3] Saving split files …")
    save_splits(X_train, X_val, y_train, y_val, output_dir)

    print("\n" + "=" * 55)
    print("Split complete.")
    print("=" * 55)

    return X_train, X_val, y_train, y_val
