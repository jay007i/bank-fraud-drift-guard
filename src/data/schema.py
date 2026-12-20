"""Data contract for Bank Account Fraud (BAF) Base dataset.

Why this file: load.py should not own column knowledge. schema.py is the
single source of truth for column lists and validation rules. Stage 3 API
schema and Stage 4 drift report reuse these same lists.
"""
import pandas as pd
from src.config import TARGET_COL, TIME_COL, CAT_COLS, NUM_COLS

MISSING_SENTINEL = -1  # BAF encodes missing in some numeric columns as -1

REQUIRED_COLS = [TARGET_COL, TIME_COL] + CAT_COLS + NUM_COLS


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Schema validation failed. Missing columns: {missing}")

    if not set(df[TARGET_COL].dropna().unique()).issubset({0, 1}):
        raise ValueError(f"{TARGET_COL} must be binary 0/1")

    months = sorted(df[TIME_COL].dropna().unique().tolist())
    if not set(months).issubset(set(range(8))):
        raise ValueError(f"Unexpected {TIME_COL} values: {months}")

    non_numeric = [c for c in NUM_COLS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric values in numeric columns: {non_numeric}")


def profile(df: pd.DataFrame) -> dict:
    month_counts = df[TIME_COL].value_counts().sort_index().to_dict()
    month_stats = df.groupby(TIME_COL)[TARGET_COL].agg(["count", "sum", "mean"])

    sentinel_counts = {
        c: int((df[c] == MISSING_SENTINEL).sum())
        for c in NUM_COLS
        if (df[c] == MISSING_SENTINEL).any()
    }
    empty_strings = {
        c: int((df[c].astype(str).str.strip() == "").sum())
        for c in CAT_COLS
        if (df[c].astype(str).str.strip() == "").any()
    }

    return {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "fraud_count": int(df[TARGET_COL].sum()),
        "fraud_rate": float(df[TARGET_COL].mean()),
        "month_counts": {int(k): int(v) for k, v in month_counts.items()},
        "month_fraud_rate": {
            int(m): float(row["mean"]) for m, row in month_stats.iterrows()
        },
        "missing_sentinel_counts": sentinel_counts,
        "empty_string_counts": empty_strings,
    }