import argparse
import hashlib
import json
import subprocess
import sys

from src.config import (
    ROOT,
    REPORTS,
    DATA_RAW,
    DATA_PROCESSED,
    STAGE2B_DIR
)


DRIFT_REPORT = REPORTS / "drift" / "drift_variant.json"

RETRAIN_REPORT = REPORTS / "retrain" / "latest.json"

CT_STATE = REPORTS / "retrain" / "ct_state.json"


# Read JSON files
def read_json(path):

    return json.loads(path.read_text(encoding="utf-8"))


# Execute another Python module
def run_module(module, *args):

    subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=ROOT,
        check=True
    )


# Generate a unique identity for the dataset
def dataset_fingerprint():

    files = [
        DATA_RAW / "Variant_I.csv",
        DATA_PROCESSED / "train_v1.parquet",
        DATA_PROCESSED / "val_v1.parquet",
        STAGE2B_DIR / "feature_contract.json"
    ]

    digest = hashlib.sha256()

    for path in files:

        with path.open("rb") as file:

            file_hash = hashlib.file_digest(file, "sha256")

            digest.update(file_hash.digest())

    return digest.hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true"
    )

    args = parser.parse_args()

    print("\n===== CONTINUOUS TRAINING PIPELINE =====")

    # 1. Run drift detection
    print("\nStep 1: Checking data drift...")

    run_module(
        "src.monitor.drift_report",
        "--source",
        "variant"
    )

    drift = read_json(DRIFT_REPORT)

    # 2. Check if retraining is required
    if (
        drift["source"] != "variant"
        or drift["status"] != "DRIFT"
        or not drift["retrain_candidate"]
    ):

        print("No retraining required.")
        return

    print("Drift detected.")

    # 3. Identify the current dataset
    batch_id = dataset_fingerprint()

    # 4. Prevent duplicate training
    if CT_STATE.exists():

        previous = read_json(CT_STATE)

        if previous["batch_id"] == batch_id:

            print("Dataset already processed.")
            print("Skipping duplicate retraining.")
            return

    # 5. Test pipeline without training
    if args.dry_run:

        print("Dry run completed.")
        print("Retraining would be triggered.")
        return

    # 6. Train candidate model
    print("\nStep 2: Training candidate model...")

    run_module("src.retrain.train_candidate")

    # 7. Read evaluation result
    report = read_json(RETRAIN_REPORT)

    # Check that the report belongs to this run
    if report["drift_timestamp"] != drift["timestamp"]:

        raise RuntimeError("Retraining report is outdated.")

    if dataset_fingerprint() != batch_id:

        raise RuntimeError("Dataset changed during training.")

    # 8. Check promotion gate
    print("\nStep 3: Checking promotion gate...")

    passed = report["gate"]["passed"]

    if passed:

        print("Candidate passed the promotion gate.")
        print("Eligible for manual promotion.")

    else:

        print("Candidate failed the promotion gate.")
        print("Existing champion retained.")

    # 9. Save CT execution state
    state = {
        "batch_id": batch_id,
        "run_id": report["run_id"],
        "champion_version": report["champion_version"],
        "candidate_version": report["candidate_version"],
        "gate_passed": passed,
        "timestamp": report["timestamp"]
    }

    CT_STATE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = CT_STATE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(state, indent=2),
        encoding="utf-8"
    )

    temporary.replace(CT_STATE)

    print("\nCT pipeline completed successfully.")


if __name__ == "__main__":

    main()