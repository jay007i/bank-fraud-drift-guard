from src.config import (
    MODEL_NAME,
    TARGET_COL,
    ROOT,
    DATA_RAW
)


def test_config_contract():

    assert MODEL_NAME == "bank_fraud_model"
    assert TARGET_COL == "fraud_bool"


def test_paths_point_at_project():

    assert (ROOT / "src" / "config.py").is_file()

    assert DATA_RAW == ROOT / "data" / "raw"

    assert DATA_RAW.exists()