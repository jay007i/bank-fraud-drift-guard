import pandas as pd
from src.config import DATA_PROCESSED, TIME_COL

# Adjust only if profile shows month 0 is too small (see stage1_profile.json)
TRAIN_MONTHS = (0, 1, 2, 3, 4)
VAL_MONTHS = (5, 6)
TEST_MONTHS = (7,)


def temporal_split(df: pd.DataFrame, train_months=TRAIN_MONTHS,
                   val_months=VAL_MONTHS, test_months=TEST_MONTHS):
    train = df[df[TIME_COL].isin(train_months)].copy()
    val = df[df[TIME_COL].isin(val_months)].copy()
    test = df[df[TIME_COL].isin(test_months)].copy()

    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("One split is empty. Check month choices against profile.")

    # Leakage guard: strict temporal ordering between splits
    assert train[TIME_COL].max() < val[TIME_COL].min(), "Temporal order violated (train/val)"
    assert val[TIME_COL].max() < test[TIME_COL].min(), "Temporal order violated (val/test)"

    return train, val, test


def save_splits(train, val, test, version="v1"):
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": DATA_PROCESSED / f"train_{version}.parquet",
        "val": DATA_PROCESSED / f"val_{version}.parquet",
        "test": DATA_PROCESSED / f"test_{version}.parquet",
    }
    train.to_parquet(paths["train"], index=False)
    val.to_parquet(paths["val"], index=False)
    test.to_parquet(paths["test"], index=False)
    return paths