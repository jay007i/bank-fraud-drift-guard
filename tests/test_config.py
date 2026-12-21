# tests/test_config.py
from src.config import MODEL_NAME, TARGET_COL

def test_config_contract():
    assert MODEL_NAME == "bank_fraud_model"
    assert TARGET_COL == "fraud_bool"
def test_paths_point_at_project():
    from src.config import ROOT, DATA_RAW
    assert ROOT.name == "bank-fraud-drift-guard"
    assert DATA_RAW.exists()
