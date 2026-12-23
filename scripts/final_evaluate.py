import hashlib
import json
from datetime import datetime, timezone

import joblib
import pandas as pd

from sklearn.metrics import confusion_matrix, f1_score

from src.config import (
    ARTIFACTS,
    DATA_PROCESSED,
    STAGE2B_DIR,
    REPORTS,
    DEFAULT_THRESHOLD
)

from src.retrain.evaluate import evaluate_with_risk


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    version = "3"

    output = REPORTS / f"final_test_v{version}.json"

    # Avoid repeatedly evaluating the final test set
    if output.exists():

        print(output.read_text())
        print("Final evaluation already completed.")
        return

    # 1. Load the approved model release
    release = ARTIFACTS / "releases" / f"v{version}"

    manifest = json.loads(
        (release / "manifest.json").read_text()
    )

    model_path = release / "model.pkl"

    contract_path = (
        STAGE2B_DIR / "feature_contract.json"
    )

    contract = json.loads(
        contract_path.read_text()
    )

    features = contract["features"]

    # 2. Verify model integrity
    assert manifest["model_version"] == version

    assert manifest["threshold"] == DEFAULT_THRESHOLD

    assert sha256(model_path) == manifest["sha256"]

    assert (
        sha256(contract_path)
        == manifest["feature_contract_sha256"]
    )

    model = joblib.load(model_path)

    assert list(model.feature_names_in_) == features

    # 3. Load the unseen test dataset
    test_path = DATA_PROCESSED / "test_v1.parquet"

    test = pd.read_parquet(test_path)

    assert set(test["month"].unique()) == {7}

    assert set(test["fraud_bool"].unique()) == {0, 1}

    # 4. Evaluate the model
    metrics = evaluate_with_risk(
        model,
        test,
        contract
    )

    positive_index = list(model.classes_).index(1)

    scores = model.predict_proba(
        test[features]
    )[:, positive_index]

    predictions = (
        scores >= DEFAULT_THRESHOLD
    ).astype(int)

    y = test["fraud_bool"]

    # 5. Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    # 6. Prepare final report
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": version,
        "test_month": 7,
        "test_rows": len(test),
        "threshold": DEFAULT_THRESHOLD,
        "test_sha256": sha256(test_path),
        "model_sha256": manifest["sha256"],
        "fraud_rate": float(y.mean()),
        "metrics": metrics,
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "false_positive_rate": float(
            fp / (fp + tn)
        ),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp)
        }
    }

    # 7. Save final test report
    REPORTS.mkdir(
        parents=True,
        exist_ok=True
    )

    output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))

    print("\nFinal model evaluation completed.")


if __name__ == "__main__":

    main()