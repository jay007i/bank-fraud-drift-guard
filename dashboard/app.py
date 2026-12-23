import json
from pathlib import Path
import os
import pandas as pd
import requests
import streamlit as st


# Project paths
ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS = ROOT / "artifacts" / "stage2b"
REPORTS = ROOT / "reports"


# Configure page
st.set_page_config(
    page_title="Bank Fraud Drift Guard",
    page_icon="🛡️",
    layout="wide"
)


def read_json(path):

    return json.loads(path.read_text(encoding="utf-8"))


# Load expected model inputs
try:

    contract = read_json(
        ARTIFACTS / "feature_contract.json"
    )

    sample = read_json(
        ARTIFACTS / "sample_request.json"
    )

except (OSError, ValueError) as error:

    st.error(f"Cannot load model input files: {error}")
    st.stop()


# Select API connection
st.sidebar.header("API Connection")

PUBLIC_DEMO = os.getenv("BAF_HOSTED") == "1"

if PUBLIC_DEMO:

    API_URL = "http://127.0.0.1:8000"

    st.sidebar.success("AWS Cloud API")

    st.sidebar.caption(
        "Educational demonstration. Do not enter real customer data."
    )

else:

    connection = st.sidebar.radio(
        "Select API",
        ["AWS EC2", "Local FastAPI"]
    )

    API_URL = (
        "http://127.0.0.1:8001"
        if connection == "AWS EC2"
        else "http://127.0.0.1:8000"
    )

    st.sidebar.code(API_URL)

# Dashboard title
st.title("🛡️ Bank Fraud Drift Guard")

st.caption(
    "Fraud prediction, drift monitoring and model evaluation"
)


# Check API health
try:

    response = requests.get(
        f"{API_URL}/health",
        timeout=5
    )

    response.raise_for_status()

    health = response.json()

except (requests.RequestException, ValueError):

    health = {}

    st.warning("API is not reachable.")


# Display model information
c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "API Status",
    health.get("status", "Offline")
)

c2.metric(
    "Model Version",
    health.get("model_version", "N/A")
)

c3.metric(
    "Features",
    health.get("feature_count", "N/A")
)

c4.metric(
    "Model Source",
    health.get("source", "N/A")
)


# Create dashboard tabs
prediction_tab, drift_tab, retrain_tab = st.tabs([
    "Fraud Prediction",
    "Drift Monitoring",
    "Model Retraining"
])


# -------------------------------------------
# TAB 1: FRAUD PREDICTION
# -------------------------------------------

with prediction_tab:

    st.header("Fraud Prediction")

    st.caption(
        "Inputs are prefilled with a synthetic BAF sample."
    )

    payload = {}

    with st.form("prediction_form"):

        columns = st.columns(3)

        # Create inputs using the feature contract
        for i, feature in enumerate(contract["features"]):

            column = columns[i % 3]

            label = feature.replace("_", " ").title()

            if feature in contract["categorical"]:

                payload[feature] = column.text_input(
                    label,
                    value=str(sample[feature]),
                    key=feature
                )

            else:

                payload[feature] = column.number_input(
                    label,
                    value=float(sample[feature]),
                    format="%.8f",
                    key=feature
                )

        submitted = st.form_submit_button(
            "Predict Fraud",
            type="primary"
        )

    # Call FastAPI
    if submitted:

        st.session_state.pop("prediction_result", None)

        try:

            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=15
            )

            response.raise_for_status()

            st.session_state["prediction_result"] = {
                "url": API_URL,
                "data": response.json()
            }

        except (requests.RequestException, ValueError) as error:

            st.error(f"Prediction failed: {error}")


    saved = st.session_state.get("prediction_result")

    if saved and saved["url"] == API_URL:

        result = saved["data"]

        score = float(result["fraud_score"])

        st.subheader("Latest Prediction Result")

        c1, c2, c3 = st.columns(3)

        c1.metric("Fraud Risk Score", f"{score:.2%}")

        c2.metric(
            "Threshold",
            f'{result["threshold"]:.2%}'
        )

        c3.metric(
            "Model Version",
            result["model_version"]
        )

        st.progress(score)

        if result["prediction"] == 1:

            st.error("High risk — Flagged for review")

        else:

            st.success("Not flagged at current threshold")

        st.caption(
            "The model score is not a confirmed fraud finding."
        )


# -------------------------------------------
# TAB 2: DRIFT MONITORING
# -------------------------------------------

with drift_tab:

    st.header("Data Drift")

    source = st.selectbox(
        "Monitoring source",
        ["variant", "validation", "variant_matched", "logs"]
    )

    report_path = (
        REPORTS / "drift" / f"drift_{source}.json"
    )

    csv_path = (
        REPORTS / "drift" / f"psi_{source}.csv"
    )

    st.caption("Saved local monitoring reports")

    if report_path.exists():

        report = read_json(report_path)

        c1, c2, c3 = st.columns(3)

        c1.metric("Drift Status", report["status"])

        c2.metric(
            "Drifted Features",
            len(report.get("drifted_features", []))
        )

        c3.metric(
            "Maximum PSI",
            round(report.get("max_psi", 0), 4)
        )

        st.caption(f'Report time: {report["timestamp"]}')

        if report["status"] == "DRIFT":

            st.warning("Significant data drift detected.")

        if (
            csv_path.exists()
            and report["status"] != "INSUFFICIENT_DATA"
        ):

            table = pd.read_csv(csv_path)

            table = table.sort_values(
                "psi",
                ascending=False
            )

            st.bar_chart(
                table.head(10).set_index("feature")["psi"]
            )

            st.dataframe(table, hide_index=True)

        if report["status"] == "INSUFFICIENT_DATA":

            st.info("Not enough data to calculate drift.")

    else:

        st.info("No monitoring report found.")


# -------------------------------------------
# TAB 3: MODEL RETRAINING
# -------------------------------------------

with retrain_tab:

    st.header("Champion vs Candidate")

    report_path = REPORTS / "retrain" / "latest.json"

    st.caption("Saved local retraining evaluation")

    if report_path.exists():

        report = read_json(report_path)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Champion",
            report["champion_version"]
        )

        c2.metric(
            "Candidate",
            report["candidate_version"]
        )

        c3.metric(
            "Training Rows",
            f'{report["training_rows"]:,}'
        )

        source = st.selectbox(
            "Evaluation dataset",
            ["variant", "base"]
        )

        champion = report["champion"][source]["all"]
        candidate = report["candidate"][source]["all"]

        metrics = [
            "average_precision",
            "roc_auc",
            "recall",
            "precision"
        ]

        comparison = pd.DataFrame({
            "Metric": metrics,
            "Champion": [champion[m] for m in metrics],
            "Candidate": [candidate[m] for m in metrics]
        })

        st.bar_chart(
            comparison.set_index("Metric")
        )

        st.dataframe(
            comparison.round(4),
            hide_index=True
        )

        if report["gate"]["passed"]:

            st.success("Candidate passed promotion gate.")

        else:

            st.error("Candidate rejected. Champion retained.")

        failed_checks = [
            name
            for name, passed in report["gate"]["checks"].items()
            if not passed
        ]

        if failed_checks:

            st.write("Failed checks:")

            for check in failed_checks:

                st.write(f"- {check}")

    else:

        st.info("No retraining report found.")