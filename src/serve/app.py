
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Lock
import hashlib
from pathlib import Path
import json
import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from src.config import ARTIFACTS
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import ConfigDict, FiniteFloat, create_model

from src.config import (
    MODEL_NAME,
    REPORTS,
    STAGE2B_DIR,
    MLFLOW_URI,
    DEFAULT_THRESHOLD
)


# Read the expected input columns
contract = json.loads(
    (STAGE2B_DIR / "feature_contract.json").read_text()
)

FEATURES = contract["features"]

# Create the API input schema
fields = {
    c: (str, ...) if c in contract["categorical"]
    else (FiniteFloat, ...)
    for c in FEATURES
}

FraudRequest = create_model(
    "FraudRequest",
    __config__=ConfigDict(
        extra="forbid",
        strict=True
    ),
    **fields
)

log_lock = Lock()


# Load the champion when the API starts
@asynccontextmanager
async def lifespan(app: FastAPI):

    source = os.getenv("MODEL_SOURCE", "mlflow")

    if source == "mlflow":

        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_registry_uri(MLFLOW_URI)

        version = MlflowClient().get_model_version_by_alias(
            MODEL_NAME, "champion"
        ).version

        model = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{version}"
        )

    elif source == "pickle":

        bundle = Path(os.getenv(
            "MODEL_BUNDLE_DIR",
            str(ARTIFACTS / "deploy")
        ))

        manifest = json.loads(
            (bundle / "manifest.json").read_text()
        )

        model_path = bundle / "model.pkl"

        contract_path = (
            STAGE2B_DIR / "feature_contract.json"
        )

        if manifest["threshold"] != DEFAULT_THRESHOLD:
            raise ValueError(
                "Deployment threshold mismatch"
            )

        if (
            hashlib.sha256(
                model_path.read_bytes()
            ).hexdigest() != manifest["sha256"]
        ):
            raise ValueError(
                "Deployment model checksum mismatch"
            )

        if (
            hashlib.sha256(
                contract_path.read_bytes()
            ).hexdigest() != manifest["feature_contract_sha256"]
        ):
            raise ValueError(
                "Deployment feature contract mismatch"
            )

        version = manifest["model_version"]

        model = joblib.load(model_path)

    else:
        raise ValueError(
            "MODEL_SOURCE must be mlflow or pickle"
        )

    if list(model.feature_names_in_) != FEATURES:
        raise ValueError(
            "Model inputs do not match feature_contract.json"
        )

    app.state.model = model
    app.state.version = str(version)
    app.state.source = source

    REPORTS.mkdir(parents=True, exist_ok=True)

    yield


app = FastAPI(
    title="Bank Account Fraud Guard",
    lifespan=lifespan
)


# Check if our API is running
@app.get("/health")
def health():

    return {
        "status": "ready",
        "model_version": app.state.version,
        "source": app.state.source,
        "feature_count": len(FEATURES)
    }


# Predict whether an application is fraudulent
@app.post("/predict")
def predict(request: FraudRequest):

    data = request.model_dump()

    frame = pd.DataFrame(
        [data], columns=FEATURES
    )

    fraud_index = list(
        app.state.model.classes_
    ).index(1)

    score = float(
        app.state.model.predict_proba(frame)[0, fraud_index]
    )

    result = {
        "fraud_score": score,
        "prediction": int(score >= DEFAULT_THRESHOLD),
        "threshold": DEFAULT_THRESHOLD,
        "model_version": app.state.version
    }

    # Save prediction logs for drift monitoring
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": data,
        **result
    }

    with log_lock:
        with (
            REPORTS / "prediction_logs.jsonl"
        ).open("a", encoding="utf-8") as f:

            f.write(json.dumps(record) + "\n")

    return result
