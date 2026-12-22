import json
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.tracking import MlflowClient
from sklearn.base import clone

from src.config import (
    ROOT,
    DATA_RAW,
    DATA_PROCESSED,
    REPORTS,
    STAGE2B_DIR,
    MLFLOW_URI,
    MODEL_NAME,
    DEFAULT_THRESHOLD
)

from src.retrain.evaluate import (
    evaluate_with_risk,
    promotion_gate
)


def main():

    # 1. Check whether drift requires retraining
    drift = json.loads(
        (REPORTS / "drift" / "drift_variant.json").read_text()
    )

    if drift["source"] != "variant" or not (
        drift["status"] == "DRIFT"
        and drift["retrain_candidate"]
    ):
        print("No retraining alert. Skipping.")
        return

    # 2. Load the model feature contract
    contract = json.loads(
        (STAGE2B_DIR / "feature_contract.json").read_text()
    )

    features = contract["features"]
    cols = features + ["fraud_bool", "month"]

    # 3. Load existing and recent data
    train_base = pd.read_parquet(
        DATA_PROCESSED / "train_v1.parquet",
        columns=cols
    )

    val_base = pd.read_parquet(
        DATA_PROCESSED / "val_v1.parquet",
        columns=cols
    )

    variant = pd.read_csv(
        DATA_RAW / "Variant_I.csv",
        usecols=cols
    )

    # 4. Create retraining dataset
    train = pd.concat([
        train_base.loc[train_base["month"].isin(range(5))],
        variant.loc[variant["month"] == 5]
    ], ignore_index=True)

    holdouts = {
        "variant": variant.loc[variant["month"] == 6],
        "base": val_base.loc[val_base["month"] == 6]
    }

    # 5. Check exact data overlap
    train_hash = pd.util.hash_pandas_object(
        train[features], index=False
    )

    for name, frame in holdouts.items():

        if frame["fraud_bool"].nunique() != 2:
            raise ValueError(
                f"{name}: missing a target class"
            )

        hashes = pd.util.hash_pandas_object(
            frame[features], index=False
        )

        if hashes.isin(train_hash).any():
            raise ValueError(
                f"{name}: training/evaluation overlap"
            )

    # 6. Connect to MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_registry_uri(MLFLOW_URI)

    client = MlflowClient()

    champion_version = client.get_model_version_by_alias(
        MODEL_NAME, "champion"
    ).version

    champion = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{champion_version}"
    )

    if list(champion.feature_names_in_) != features:
        raise ValueError("Champion feature contract mismatch")

    # 7. Train a fresh candidate model
    candidate = clone(champion)

    print(
        f"Training candidate on {len(train)} rows...",
        flush=True
    )

    candidate.fit(
        train[features],
        train["fraud_bool"]
    )

    # 8. Evaluate both models
    old = {
        name: evaluate_with_risk(
            champion, frame, contract
        )
        for name, frame in holdouts.items()
    }

    new = {
        name: evaluate_with_risk(
            candidate, frame, contract
        )
        for name, frame in holdouts.items()
    }

    gate = promotion_gate(old, new)

    # 9. Create MLflow experiment
    experiment = "bank-fraud-stage5"

    if client.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(
            experiment,
            artifact_location=(
                ROOT / "mlruns" / "stage5"
            ).as_uri()
        )

    mlflow.set_experiment(experiment)

    with mlflow.start_run(
        run_name="drift-retraining"
    ) as run:

        # 10. Log parameters and metrics
        mlflow.log_params({
            "champion_version": champion_version,
            "training_rows": len(train),
            "training_period": "Base 0-4 + Variant I 5",
            "evaluation_period": "Variant I 6 and Base 6",
            "threshold": DEFAULT_THRESHOLD
        })

        for role, results in [
            ("champion", old),
            ("candidate", new)
        ]:

            for source, slices in results.items():

                for slice_name, metrics in slices.items():

                    mlflow.log_metrics({
                        f"{role}_{source}_{slice_name}_{k}": v
                        for k, v in metrics.items()
                    })

        # 11. Save and register candidate
        info = mlflow.sklearn.log_model(
            candidate,
            name="model",
            serialization_format="cloudpickle",
            pip_requirements=str(
                STAGE2B_DIR / "requirements.txt"
            )
        )

        version = mlflow.register_model(
            info.model_uri, MODEL_NAME
        ).version

        # 12. Verify registered model
        restored = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{version}"
        )

        sample = holdouts["variant"][features].head(10)

        np.testing.assert_allclose(
            restored.predict_proba(sample),
            candidate.predict_proba(sample),
            rtol=1e-5,
            atol=1e-7
        )

        client.set_model_version_tag(
            MODEL_NAME,
            version,
            "stage5_gate_passed",
            str(gate["passed"]).lower()
        )

        mlflow.set_tag(
            "gate_passed",
            str(gate["passed"]).lower()
        )

        # 13. Prepare comparison report
        report = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "drift_timestamp": drift["timestamp"],
            "run_id": run.info.run_id,
            "champion_version": str(champion_version),
            "candidate_version": str(version),
            "training_rows": len(train),
            "threshold": DEFAULT_THRESHOLD,
            "champion": old,
            "candidate": new,
            "gate": gate
        }

        mlflow.log_dict(report, "comparison.json")

    # 14. Save local report
    folder = REPORTS / "retrain"

    folder.mkdir(parents=True, exist_ok=True)

    (folder / "latest.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

    print("Champion alias unchanged.")


if __name__ == "__main__":
    main()