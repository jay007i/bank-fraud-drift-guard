import argparse
import hashlib
import json

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow.tracking import MlflowClient

from src.config import (
    ARTIFACTS,
    STAGE2B_DIR,
    MLFLOW_URI,
    MODEL_NAME,
    DEFAULT_THRESHOLD
)

from src.retrain.evaluate import promotion_gate


def aliases(client):

    return client.get_registered_model(
        MODEL_NAME
    ).aliases


def verified_model(version):

    contract = json.loads(
        (STAGE2B_DIR / "feature_contract.json").read_text()
    )

    features = contract["features"]

    model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{version}"
    )

    if list(model.feature_names_in_) != features:
        raise ValueError("Model feature contract mismatch")

    if list(model.classes_) != [0, 1]:
        raise ValueError("Model class mismatch")

    sample = json.loads(
        (STAGE2B_DIR / "sample_request.json").read_text()
    )

    scores = model.predict_proba(
        pd.DataFrame([sample])[features]
    )

    if not np.isfinite(scores).all() or not (
        (scores >= 0).all() and (scores <= 1).all()
    ):
        raise ValueError("Invalid prediction")

    return model


def promote(client, version):

    current = str(aliases(client)["champion"])
    version = str(version)

    if version == current:
        return "Already champion"

    mv = client.get_model_version(
        MODEL_NAME, version
    )

    # Check the registered candidate
    if (
        mv.status != "READY"
        or mv.tags.get("stage5_gate_passed") != "true"
    ):
        return "REJECTED: candidate did not pass the promotion gate"

    run = client.get_run(mv.run_id)

    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("gate_passed") != "true"
    ):
        return "REJECTED: no successful evaluation run"

    # Read the original comparison from MLflow
    with TemporaryDirectory() as temp:

        path = client.download_artifacts(
            mv.run_id,
            "comparison.json",
            temp
        )

        report = json.loads(Path(path).read_text())

    # Prevent promotion using an outdated comparison
    if (
        report["run_id"] != mv.run_id
        or str(report["candidate_version"]) != version
        or str(report["champion_version"]) != current
        or report["threshold"] != DEFAULT_THRESHOLD
    ):
        return "REJECTED: comparison does not match current champion"

    # Recalculate all promotion conditions
    gate = promotion_gate(
        report["champion"],
        report["candidate"]
    )

    if gate != report["gate"] or not gate["passed"]:
        return "REJECTED: metrics do not pass the gate"

    verified_model(version)

    if str(aliases(client)["champion"]) != current:
        return "REJECTED: champion changed during verification"

    # Preserve old champion
    client.set_registered_model_alias(
        MODEL_NAME,
        "previous_champion",
        current
    )

    # Activate new champion
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        version
    )

    return f"PROMOTED: version {current} -> {version}"


def rollback(client):

    state = aliases(client)

    current = str(state["champion"])
    previous = state.get("previous_champion")

    if previous is None or str(previous) == current:
        return "No previous champion available for rollback"

    previous = str(previous)

    verified_model(previous)

    if str(aliases(client)["champion"]) != current:
        return "REJECTED: champion changed during verification"

    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        previous
    )

    client.delete_registered_model_alias(
        MODEL_NAME,
        "previous_champion"
    )

    return f"ROLLED BACK: version {current} -> {previous}"


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def export_champion(client):

    version = str(aliases(client)["champion"])

    model = verified_model(version)

    folder = ARTIFACTS / "releases" / f"v{version}"

    contract_path = (
        STAGE2B_DIR / "feature_contract.json"
    )

    if folder.exists():

        manifest = json.loads(
            (folder / "manifest.json").read_text()
        )

        if (
            manifest["model_version"] != version
            or manifest["sha256"] != sha256(folder / "model.pkl")
            or manifest["feature_contract_sha256"] != sha256(contract_path)
        ):
            raise ValueError(
                "Existing release bundle is inconsistent"
            )

        return f"Release already exists: {folder}"

    folder.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with TemporaryDirectory(
        dir=folder.parent
    ) as temp:

        temporary = Path(temp)

        joblib.dump(
            model,
            temporary / "model.pkl"
        )

        manifest = {
            "model_version": version,
            "threshold": DEFAULT_THRESHOLD,
            "sha256": sha256(temporary / "model.pkl"),
            "feature_contract_sha256": sha256(contract_path)
        }

        (temporary / "manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )

        if str(aliases(client)["champion"]) != version:
            raise RuntimeError(
                "Champion changed during export"
            )

        temporary.rename(folder)

    return f"EXPORTED: {folder}"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["status", "promote", "rollback", "export"]
    )

    parser.add_argument("--version")

    args = parser.parse_args()

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_registry_uri(MLFLOW_URI)

    client = MlflowClient()

    if args.action == "status":

        print(json.dumps(
            aliases(client), indent=2
        ))

    elif args.action == "promote":

        if not args.version:
            parser.error("promote requires --version")

        print(promote(client, args.version))

    elif args.action == "rollback":

        print(rollback(client))

    else:

        print(export_champion(client))


if __name__ == "__main__":
    main()