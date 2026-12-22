from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"

MODEL_NAME = "bank_fraud_model"
EXPERIMENT_NAME = "bank-fraud"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"

PSI_STABLE = 0.10
PSI_CAUTION = 0.25

MIN_RECALL = 0.60
MIN_AUC = 0.80

TARGET_COL = "fraud_bool"
TIME_COL = "month"

CAT_COLS = ["payment_type", "employment_status", "housing_status", "source", "device_os"]

NUM_COLS = [
    "income", "name_email_similarity", "prev_address_months_count",
    "current_address_months_count", "customer_age", "days_since_request",
    "intended_balcon_amount", "zip_count_4w", "velocity_6h", "velocity_24h",
    "velocity_4w", "bank_branch_count_8w", "date_of_birth_distinct_emails_4w",
    "credit_risk_score", "email_is_free", "phone_home_valid", "phone_mobile_valid",
    "bank_months_count", "has_other_cards", "proposed_credit_limit",
    "foreign_request", "session_length_in_minutes", "keep_alive_session",
    "device_distinct_emails_8w", "device_fraud_count",
]

FEATURES = CAT_COLS + NUM_COLS

# Stage 2B trained model directory
STAGE2B_DIR = ARTIFACTS / "stage2b"

# Local MLflow database
MLFLOW_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()

# Default threshold for API predictions
DEFAULT_THRESHOLD = 0.50