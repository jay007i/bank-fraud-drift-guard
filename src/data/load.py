import pandas as pd
from src.config import DATA_RAW
from src.data.schema import validate_schema

def load_raw(filename: str = "Base.csv") -> pd.DataFrame:
    path = DATA_RAW / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the Kaggle file in data/raw/ or run `dvc pull`."
        )
    df = pd.read_csv(path)
    validate_schema(df)
    return df

def load_variant(filename: str = "Variant_I.csv") -> pd.DataFrame:
    path = DATA_RAW / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the variant from Kaggle.")
    df = pd.read_csv(path)
    validate_schema(df)  # BAF variants share the Base schema; adjust if yours differs
    return df