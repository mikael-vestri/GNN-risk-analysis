"""
feature_engineering.py
----------------------
Creates new features from the preprocessed IEEE-CIS dataset.

All aggregation functions receive the full dataframe and return it with new
columns appended. No target-derived features are created to avoid leakage.

⚠️  Leakage note: aggregations here are computed on the full training set.
    In Step 3 (train/test split), they must be recomputed exclusively on the
    training fold and then applied to the validation fold via a lookup.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ── Step 2.1 — Temporal features ─────────────────────────────────────────────

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose TransactionDT (seconds elapsed from a reference point) into
    human-readable time units that can expose cyclic fraud patterns.

    - hour      : hour of day (0–23) — fraudsters tend to act late at night
    - day       : absolute day number — captures weekly seasonality
    - week      : week number — useful for longer-term trend features
    - is_night  : 1 if transaction happened between 00:00 and 05:59

    Uses pd.concat to add all columns at once and avoid DataFrame fragmentation.
    """
    dt = df["TransactionDT"]
    hour = (dt % 86400) // 3600

    new_cols = pd.DataFrame({
        "hour":     hour,
        "day":      dt // 86400,
        "week":     dt // 86400 // 7,
        "is_night": (hour < 6).astype(int),
    }, index=df.index)

    df = pd.concat([df, new_cols], axis=1)
    print("  Added temporal features: hour, day, week, is_night")
    return df


# ── Step 2.2 — Card-based aggregations ───────────────────────────────────────

def add_card_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction behaviour per card (card1 as primary card proxy).

    These features capture the historical pattern of each card:
    - card1_tx_count          : total number of transactions
    - card1_mean_amt          : average transaction amount
    - card1_std_amt           : standard deviation of amounts (spending variance)
    - card1_max_amt           : largest transaction ever seen for this card
    - amt_to_card1_mean_ratio : current amount relative to card's average
                                (values >> 1 indicate unusually large purchases)
    """
    grp = df.groupby("card1")["TransactionAmt"]

    mean_amt = grp.transform("mean")
    new_cols = pd.DataFrame({
        "card1_tx_count":          grp.transform("count"),
        "card1_mean_amt":          mean_amt,
        "card1_std_amt":           grp.transform("std").fillna(0),
        "card1_max_amt":           grp.transform("max"),
        # Ratio: how anomalous is this transaction compared to the card's baseline?
        "amt_to_card1_mean_ratio": df["TransactionAmt"] / (mean_amt + 1e-9),
    }, index=df.index)

    df = pd.concat([df, new_cols], axis=1)
    print("  Added card1 aggregations: tx_count, mean_amt, std_amt, max_amt, ratio")
    return df


# ── Step 2.3 — Address-based aggregations ────────────────────────────────────

def add_addr_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction behaviour per billing address region (addr1).

    addr1 serves as a proxy for geographic location. Regions with unusually
    high transaction counts or amounts can signal fraud rings operating in
    a specific area.

    - addr1_tx_count : number of transactions from this address region
    - addr1_mean_amt : average transaction amount from this region
    """
    grp = df.groupby("addr1")["TransactionAmt"]

    new_cols = pd.DataFrame({
        "addr1_tx_count": grp.transform("count"),
        "addr1_mean_amt": grp.transform("mean"),
    }, index=df.index)

    df = pd.concat([df, new_cols], axis=1)
    print("  Added addr1 aggregations: tx_count, mean_amt")
    return df


# ── Step 2.4 — Device-based aggregations ─────────────────────────────────────

def add_device_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction behaviour per device (DeviceInfo).

    A device used in many transactions with high average amounts is a
    stronger fraud signal than a device seen only once.

    - device_tx_count : number of transactions from this device
    - device_mean_amt : average transaction amount from this device
    """
    grp = df.groupby("DeviceInfo")["TransactionAmt"]

    new_cols = pd.DataFrame({
        "device_tx_count": grp.transform("count"),
        "device_mean_amt": grp.transform("mean"),
    }, index=df.index)

    df = pd.concat([df, new_cols], axis=1)
    print("  Added DeviceInfo aggregations: tx_count, mean_amt")
    return df


# ── Master pipeline function ──────────────────────────────────────────────────

def run_feature_engineering(input_path: str | Path,
                            output_path: str | Path) -> pd.DataFrame:
    """
    Load the preprocessed dataset, apply all feature engineering steps,
    and save the enriched dataset.

    Parameters
    ----------
    input_path  : path to train_processed.csv (output of Step 1)
    output_path : destination path for the featured CSV
    """
    print("=" * 55)
    print("STEP 2 — Feature Engineering")
    print("=" * 55)

    print(f"\n[0] Loading preprocessed data from:\n    {input_path}")
    df = pd.read_csv(input_path)
    # Defragment the DataFrame after loading — a wide CSV (400+ cols) arrives
    # internally split across many memory blocks, which triggers PerformanceWarning
    # when new columns are added. copy() consolidates it into a single block.
    df = df.copy()
    print(f"  → {df.shape[0]:,} rows × {df.shape[1]} cols")

    print("\n[1/4] Adding temporal features …")
    df = add_temporal_features(df)

    print("\n[2/4] Adding card-based aggregations …")
    df = add_card_aggregations(df)

    print("\n[3/4] Adding address-based aggregations …")
    df = add_addr_aggregations(df)

    print("\n[4/4] Adding device-based aggregations …")
    df = add_device_aggregations(df)

    new_cols = ["hour", "day", "week", "is_night",
                "card1_tx_count", "card1_mean_amt", "card1_std_amt",
                "card1_max_amt", "amt_to_card1_mean_ratio",
                "addr1_tx_count", "addr1_mean_amt",
                "device_tx_count", "device_mean_amt"]

    print(f"\n[Saving] Writing featured dataset …")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved → {output_path}  ({output_path.stat().st_size / 1e6:.1f} MB)")

    print("\n" + "=" * 55)
    print(f"Feature engineering complete.")
    print(f"Final shape : {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"New features: {len(new_cols)}  →  {new_cols}")
    print("=" * 55)

    return df
