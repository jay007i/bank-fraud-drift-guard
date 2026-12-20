import pandas as pd
import pytest
from src.config import TARGET_COL, TIME_COL, CAT_COLS, NUM_COLS
from src.data.schema import validate_schema, REQUIRED_COLS
from src.data.split import temporal_split


def valid_df(n_per_month=10):
    rows = []
    for month in range(8):
        for i in range(n_per_month):
            row = {TARGET_COL: i % 2, TIME_COL: month}
            for c in CAT_COLS:
                row[c] = "A"
            for c in NUM_COLS:
                row[c] = 1.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_schema_fails_on_missing_column():
    df = pd.DataFrame({TARGET_COL: [0, 1]})
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(df)


def test_schema_accepts_valid_frame():
    validate_schema(valid_df())  # should not raise


def test_temporal_split_has_no_month_overlap():
    train, val, test = temporal_split(valid_df())
    assert train[TIME_COL].max() < val[TIME_COL].min()
    assert val[TIME_COL].max() < test[TIME_COL].min()