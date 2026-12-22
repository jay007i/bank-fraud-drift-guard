import hashlib
import json
import sys

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import ROOT, MODEL_NAME, STAGE2B_DIR, MLFLOW_URI

EXPERIMENT = "bank-fraud-stage2b"

REQUIRED_FILES = (
    "bakeoff_results.json",
    "registry.json",
    "feature_contract.json",
    "sample_request.json",
    "requirements.txt",
)


def load_inputs():
    """Fail fast with an actionable message if the bakeoff hasn't run."""
    missing = [
        str(STAGE2B_DIR / f)
        for f in REQUIRED_FILES
        if not (STAGE2B_DIR / f).is_file()
    ]

    results = None
    if (STAGE2B_DIR / "bakeoff_results.json").is_file():
        results = json.loads(
            (STAGE2B_DIR / "bakeoff_results.json").read_text(encoding="utf-8")
        )
        missing += [
            str(STAGE2B_DIR / "all_models" / f"model_{name}.pkl")
            for name in results
            if not (STAGE2B_DIR / "all_models" / f"model_{name}.pkl").is_file()
        ]

    if missing:
        sys.exit(
            "[stage2b] Missing input artifacts:\n  - "
            + "\n  - ".join(missing)
            + "\n\nThis script only REGISTERS models; it does not train them."
            "\nRun the Stage 2B bakeoff/training step first, then re-run:"
            "\n  python -m src.train.register_stage2b"
        )

    roles = json.loads(
        (STAGE2B_DIR / "registry.json").read_text(encoding="utf-8")
    )["aliases"]

    contract = json.loads(
        (STAGE2B_DIR / "feature_contract.json").read_text(encoding="utf-8")
    )

    example = pd.DataFrame(
        [json.loads(
            (STAGE2B_DIR / "sample_request.json").read_text(encoding="utf-8")
        )]
    )[contract["features"]]

    return results, roles, example


def main():
    results, roles, example = load_inputs()

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_registry_uri(MLFLOW_URI)
    client = MlflowClient()

    if client.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(
            EXPERIMENT,
            artifact_location=(ROOT / "mlruns" / "stage2b").as_uri(),
        )
    exp = mlflow.set_experiment(EXPERIMENT)

    finalists = {r["family"]: alias for alias, r in roles.items()}
    versions = {}

    for name, result in results.items():
        path = STAGE2B_DIR / "all_models" / f"model_{name}.pkl"

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != result["sha256"]:
            sys.exit(f"[stage2b] SHA256 mismatch for {path} — re-run the bakeoff.")

        old_runs = client.search_runs(
            [exp.experiment_id],
            filter_string=(
                f"tags.fit_sha256 = '{digest}' "
                "AND attributes.status = 'FINISHED'"
            ),
        )

        if old_runs:
            run_id = old_runs[0].info.run_id
        else:
            with mlflow.start_run(run_name=name) as run:
                run_id = run.info.run_id
                mlflow.set_tag("fit_sha256", digest)
                mlflow.log_params(result["best_params"])
                mlflow.log_metric("cv_best_pr_auc", result["cv_best_pr_auc"])
                mlflow.log_metric("elapsed_sec", result["elapsed_sec"])
                for split, prefix in [("val", "val_"), ("val_risky", "risky_")]:
                    mlflow.log_metrics({
                        prefix + k: float(v)
                        for k, v in result[split].items()
                        if v is not None
                    })

        if name not in finalists:
            continue

        model = joblib.load(path)

        # Log the model into the run if it isn't there yet
        # (handles reused runs that were logged without a model).
        uri = client.get_run(run_id).data.tags.get("model_uri")
        if uri is None:
            with mlflow.start_run(run_id=run_id):
                info = mlflow.sklearn.log_model(
                    model,
                    name="model",
                    serialization_format="cloudpickle",
                    pip_requirements=str(STAGE2B_DIR / "requirements.txt"),
                )
                mlflow.set_tag("model_uri", info.model_uri)
            uri = info.model_uri

        # FIX: dedupe by run_id. version.source is a resolved artifact
        # path, never equal to the "runs:/..." URI.
        mv = next(
            (v for v in client.search_model_versions(f"name = '{MODEL_NAME}'")
             if v.run_id == run_id),
            None,
        )
        if mv is None:
            mv = mlflow.register_model(uri, MODEL_NAME)

        restored = mlflow.sklearn.load_model(
            f"models:/{MODEL_NAME}/{mv.version}"
        )
        np.testing.assert_allclose(
            restored.predict_proba(example),
            model.predict_proba(example),
            rtol=1e-5,
            atol=1e-7,
        )

        versions[finalists[name]] = mv.version
        print(name, "registered version", mv.version)

    if not versions:
        sys.exit("[stage2b] No finalist family matched registry.json — nothing to alias.")

    # FIX: don't crash if this registry has no version 1.
    try:
        client.get_model_version(MODEL_NAME, "1")
    except MlflowException:
        print(f"Warning: {MODEL_NAME} version 1 not found; "
              "skipping 'stage2a_baseline' alias.")
    else:
        client.set_registered_model_alias(MODEL_NAME, "stage2a_baseline", "1")

    for alias, version in versions.items():
        client.set_registered_model_alias(MODEL_NAME, alias, version)
        print(alias, "->", version)


if __name__ == "__main__":
    main()