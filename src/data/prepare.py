"""Stage 1: load -> validate -> profile -> temporal split -> save.

Run: python -m src.data.prepare   (or `make stage1`)
"""
import json
from src.config import REPORTS, TARGET_COL, TIME_COL
from src.data.load import load_raw
from src.data.schema import profile
from src.data.split import temporal_split, save_splits


def main():
    df = load_raw("Base.csv")
    prof = profile(df)

    train, val, test = temporal_split(df)
    paths = save_splits(train, val, test, version="v1")

    summary = {
        "raw_profile": prof,
        "splits": {
            "train": {
                "rows": int(len(train)),
                "fraud_rate": float(train[TARGET_COL].mean()),
                "months": sorted(train[TIME_COL].unique().tolist()),
            },
            "val": {
                "rows": int(len(val)),
                "fraud_rate": float(val[TARGET_COL].mean()),
                "months": sorted(val[TIME_COL].unique().tolist()),
            },
            "test": {
                "rows": int(len(test)),
                "fraud_rate": float(test[TARGET_COL].mean()),
                "months": sorted(test[TIME_COL].unique().tolist()),
            },
        },
        "paths": {k: str(v) for k, v in paths.items()},
    }

    out = REPORTS / "stage1_profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()