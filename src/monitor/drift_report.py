
import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from src.config import (
    DATA_RAW,
    DATA_PROCESSED,
    REPORTS,
    STAGE2B_DIR
)

from src.monitor.psi import (
    categorical_psi,
    numerical_psi,
    classify_psi
)


SAMPLE_SIZE = 20_000
MIN_ROWS = 1_000


def sample_frame(df):

    return df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=42
    )


def load_current(source, features):

    if source == "validation":
        return pd.read_parquet(
            DATA_PROCESSED / "val_v1.parquet",
            columns=features
        )

    if source in ("variant", "variant_matched"):

        df = pd.read_csv(
            DATA_RAW / "Variant_I.csv",
            usecols=features + ["month"]
        )

        return df.loc[df["month"].isin([5, 6]), features]

    # Read the API prediction logs
    path = REPORTS / "prediction_logs.jsonl"

    if not path.exists():
        return pd.DataFrame(columns=features)

    with path.open(encoding="utf-8") as f:

        rows = [
            json.loads(line)["features"]
            for line in f
            if line.strip()
        ]

    return pd.DataFrame(rows[-SAMPLE_SIZE:])


def clean_for_evidently(df, contract):

    result = df.copy()

    for c in contract["categorical"]:
        result[c] = result[c].astype("object")

    for c in contract["numeric"]:

        result[c] = pd.to_numeric(result[c]).astype(float)

        if c in contract["missing_marker_columns"]:
            result[c] = result[c].mask(result[c] == -1)

    return result


def save_evidently(reference, current, contract, output):

    from evidently import Report, Dataset, DataDefinition
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(
        numerical_columns=contract["numeric"],
        categorical_columns=contract["categorical"]
    )

    ref = Dataset.from_pandas(
        clean_for_evidently(reference, contract),
        data_definition=definition
    )

    cur = Dataset.from_pandas(
        clean_for_evidently(current, contract),
        data_definition=definition
    )

    report = Report([DataDriftPreset()])

    evaluation = report.run(
        current_data=cur,
        reference_data=ref
    )

    evaluation.save_html(str(output))


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        choices=["validation", "variant", "variant_matched", "logs"],
        default="variant"
    )

    parser.add_argument(
        "--evidently",
        action="store_true"
    )

    args = parser.parse_args()

    # Load the 29 model input columns
    contract = json.loads(
        (STAGE2B_DIR / "feature_contract.json").read_text()
    )

    features = contract["features"]

    folder = REPORTS / "drift"
    folder.mkdir(parents=True, exist_ok=True)

    matched = args.source == "variant_matched"

    reference_file = (
        "val_v1.parquet"
        if matched
        else "train_v1.parquet"
    )

    reference = sample_frame(
        pd.read_parquet(
            DATA_PROCESSED / reference_file,
            columns=features
        )
    )

    current = sample_frame(
        load_current(args.source, features)
    )

    summary = {
        "source": args.source,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reference_months": [5, 6] if matched else [0, 1, 2, 3, 4],
        "reference_rows": len(reference),
        "current_rows": len(current),
        "min_rows": MIN_ROWS,
        "status": "INSUFFICIENT_DATA",
        "retrain_candidate": False
    }

    summary_path = folder / f"drift_{args.source}.json"

    # Do not calculate drift with insufficient data
    if len(current) < MIN_ROWS:

        summary_path.write_text(
            json.dumps(summary, indent=2)
        )

        print(f"Need at least {MIN_ROWS} rows. Found {len(current)}.")
        return

    current = current[features]

    rows = []

    # Calculate PSI for every model feature
    for c in features:

        if c in contract["categorical"]:

            value = categorical_psi(
                reference[c],
                current[c]
            )

        else:

            value = numerical_psi(
                reference[c],
                current[c],
                sentinel=c in contract["missing_marker_columns"]
            )

        rows.append({
            "feature": c,
            "psi": value,
            "status": classify_psi(value)
        })

    table = pd.DataFrame(rows).sort_values(
        "psi",
        ascending=False
    )

    drifted = table.loc[
        table["status"] == "DRIFT", "feature"
    ].tolist()

    watching = table.loc[
        table["status"] == "WATCH", "feature"
    ].tolist()

    summary.update({
        "status": "DRIFT" if drifted else "WATCH" if watching else "STABLE",
        "drifted_features": drifted,
        "watch_features": watching,
        "max_psi": float(table["psi"].max()),
        "retrain_candidate": bool(drifted) and not matched
    })

    # Save CSV and JSON reports
    table.to_csv(
        folder / f"psi_{args.source}.csv",
        index=False
    )

    summary_path.write_text(
        json.dumps(summary, indent=2)
    )

    print(table.head(10).round(4).to_string(index=False))

    print(json.dumps(summary, indent=2))

    # Optional Evidently report
    if args.evidently:

        output = folder / f"evidently_{args.source}.html"

        save_evidently(
            reference,
            current,
            contract,
            output
        )

        print("Evidently report saved:", output)


if __name__ == "__main__":
    main()
