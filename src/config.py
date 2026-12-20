from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "drift"

MODEL_NAME = "bank_fraud_model"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"

# Drift thresholds (PSI)
PSI_STABLE = 0.10
PSI_CAUTION = 0.25

# Promotion gate floors
MIN_RECALL = 0.60
MIN_AUC = 0.80

TARGET_COL = "fraud_bool"
TIME_COL = "month"