# Bank Fraud Drift Guard

An end-to-end MLOps project for bank account fraud detection,
data drift monitoring, controlled model retraining, and
automated cloud deployment.

The system detects potentially fraudulent bank account
applications and monitors changes in incoming data. When drift
is detected, it can train and evaluate a candidate model without
automatically replacing the existing champion.

## Project Highlights

- Fraud classification using LightGBM.
- Comparison of five machine learning algorithms.
- Time-based data splitting and cross-validation.
- Hyperparameter tuning for imbalanced classification.
- MLflow experiment tracking and model registry.
- DVC dataset and model artifact versioning with AWS S3.
- FastAPI prediction service with strict input validation.
- Docker-based model serving.
- Population Stability Index (PSI) and Evidently drift monitoring.
- Drift-triggered continuous training with duplicate protection.
- Champion-candidate evaluation and promotion gates.
- GitHub Actions CI/CD with automated API smoke tests.
- AWS deployment using ECR, EC2 and Systems Manager.
- Streamlit dashboard for predictions and monitoring.

## Final Model Results

The approved champion is LightGBM, registered as model
version 3 in the original MLflow registry.

The final evaluation was performed on 96,843 held-out records
from month 7 using a fixed decision threshold of 0.50.

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8963 |
| Average Precision | 0.2176 |
| Recall | 74.79% |
| Precision | 8.18% |
| F1 Score | 0.1475 |
| Risky Group Recall | 86.07% |
| False Positive Rate | 12.57% |

### Confusion Matrix

| Actual / Predicted | Not flagged | Flagged |
|---|---:|---:|
| Genuine | 83,426 | 11,989 |
| Fraudulent | 360 | 1,068 |

The model detected 1,068 of the 1,428 fraudulent applications
in the final test dataset.

The dataset is highly imbalanced, with a test fraud rate of
approximately 1.47%. Recall and average precision are therefore
important evaluation metrics.

The relatively low precision remains a limitation: many genuine
applications are flagged. Predictions should support human
review rather than automatically reject bank applications.

## System Architecture

```mermaid
flowchart TD
    A[BAF Dataset] --> B[Data Validation and Temporal Split]
    B --> C[Model Training and Tuning]
    C --> D[MLflow Tracking and Registry]
    D --> E[Approved Champion Release]

    S3[AWS S3] <-->|DVC versioning| A
    E --> S3

    E --> F[GitHub Actions CI/CD]
    F --> G[Docker Build and API Smoke Test]
    G --> H[GitHub Container Registry]
    G --> I[AWS ECR]
    I --> J[AWS Systems Manager Deployment]
    J --> K[EC2 - FastAPI Docker Container]

    L[Local Streamlit Dashboard] <-->|SSH Tunnel and API| K

    B --> M[PSI Drift Monitoring]
    M --> N{Drift Detected?}
    N -->|No| O[Keep Current Champion]
    N -->|Yes| P[Train Candidate]
    P --> Q{Promotion Gate}
    Q -->|Fail| O
    Q -->|Pass| R[Manual Promotion and Export]
    R --> E
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | scikit-learn, LightGBM, XGBoost |
| Data Processing | pandas, NumPy, PyArrow |
| Experiment Tracking | MLflow |
| Data Versioning | Git, DVC, AWS S3 |
| API | FastAPI, Uvicorn, Pydantic |
| Monitoring | PSI, Evidently |
| Containerization | Docker |
| Automation | GitHub Actions, Windows Task Scheduler |
| Cloud | AWS EC2, ECR, IAM, Systems Manager |
| Dashboard | Streamlit |
| Testing | pytest |

## Dataset

This project uses the Bank Account Fraud (BAF) Dataset Suite
published by Feedzai Research.

Dataset repository:
https://github.com/feedzai/bank-account-fraud

BAF is a synthetic dataset suite derived from anonymized
bank account opening fraud data.

The project uses:

- Base.csv for model development and temporal evaluation.
- Variant_I.csv for distribution-shift experiments.

### Temporal Data Split

| Split | Months | Records |
|---|---|---:|
| Training | 0–4 | 675,666 |
| Validation | 5–6 | 227,491 |
| Final Test | 7 | 96,843 |
| Total | 0–7 | 1,000,000 |

Temporal splitting reduces the risk of training on future
information.

Month 7 was reserved for final evaluation rather than
hyperparameter tuning.

The final model uses 29 input features. The feature contract
defines the expected numerical and categorical inputs.

## Model Development

The Stage 2B model comparison evaluates five algorithms using
time-aware cross-validation and hyperparameter tuning.

The available notebook supports optional GPU acceleration for
compatible boosting libraries. The reported FAST-mode comparison
below was completed using CPU execution.

Tuning used a smaller training sample, followed by fitting the
selected configurations on the full training split.

### Model Comparison

| Model | Validation AP | Validation ROC-AUC | Recall at 0.50 |
|---|---:|---:|---:|
| LightGBM | **0.1839** | **0.8936** | 76.06% |
| Histogram Gradient Boosting | 0.1832 | 0.8928 | 76.97% |
| XGBoost | 0.1820 | 0.8934 | 76.86% |
| Logistic Regression | 0.1536 | 0.8820 | 73.33% |
| Random Forest | 0.1324 | 0.8756 | 45.99% |

LightGBM was selected as the champion based on its validation
average precision and overall performance.

Histogram Gradient Boosting was retained as a challenger.

## MLflow Experiment Tracking

MLflow records:

- Model parameters.
- Cross-validation and evaluation metrics.
- Model artifacts.
- Training runs.
- Registered model versions.
- Champion and challenger aliases.
- Candidate promotion results.

The original project uses a persistent local SQLite-backed
MLflow registry.

Approved model artifacts are exported into versioned release
directories with SHA256 checksums.

## FastAPI Prediction Service

The API exposes the following endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| /health | GET | Model version and service readiness |
| /predict | POST | Fraud risk prediction |
| /docs | GET | Interactive Swagger documentation |

The prediction API validates all 29 required input features.

Example health response:

```json
{
  "status": "ready",
  "model_version": "3",
  "source": "pickle",
  "feature_count": 29
}
```

The prediction response contains:

- Fraud risk score.
- Binary classification at the configured threshold.
- Decision threshold.
- Model version.

Prediction logs are saved for monitoring. The deployed Docker
container uses a persistent reports volume.

## Drift Monitoring

The project uses Population Stability Index (PSI) to measure
changes in feature distributions.

| PSI Range | Status |
|---|---|
| Below 0.10 | Stable |
| 0.10 to below 0.25 | Watch |
| 0.25 or above | Drift |

### Observed Drift Results

Comparing the training period with Variant I produced
significant drift in four features.

| Feature | PSI | Status |
|---|---:|---|
| velocity_4w | 3.7874 | Drift |
| velocity_24h | 1.1258 | Drift |
| velocity_6h | 0.6099 | Drift |
| zip_count_4w | 0.2581 | Drift |

A separate time-matched comparison between Base and Variant I
for months 5–6 produced a maximum PSI of approximately 0.0446.

This comparison helps distinguish temporal changes from
differences between dataset variants.

PSI detects distribution changes. It does not independently
prove that model accuracy has decreased.

## Continuous Training and Model Protection

When significant drift is detected, the CT pipeline:

1. Generates a current drift report.
2. Checks whether retraining is required.
3. Calculates a dataset fingerprint.
4. Skips the last processed dataset if unchanged.
5. Trains a fresh candidate using available labeled data.
6. Evaluates both the champion and candidate.
7. Registers the candidate and logs metrics in MLflow.
8. Applies the promotion gate.

Model promotion is deliberately kept manual after the
candidate passes all evaluation conditions.

### Retraining Experiment

The candidate was trained using 794,988 records from the
original training period and an additional Variant I batch.

Both models were evaluated using the month 6 holdouts.

| Variant I Metric | Champion v3 | Candidate v6 |
|---|---:|---:|
| Average Precision | 0.1577 | 0.1634 |
| ROC-AUC | 0.8792 | 0.8819 |
| Recall | 71.17% | 78.00% |
| Precision | 6.50% | 5.58% |

**Promotion result: Rejected**

Although the candidate improved recall and average precision
on Variant I, it failed the precision retention checks on both
Base and Variant I.

The existing champion was retained.

The local CT scheduler runs through Windows Task Scheduler.
It requires the host computer to be available and uses
predefined labeled dataset batches rather than a live bank feed.

## CI/CD Pipeline

GitHub Actions automates:

1. Python dependency installation and unit tests.
2. Temporary AWS authentication through OIDC.
3. Approved artifact retrieval from DVC and AWS S3.
4. Docker image building.
5. API health, prediction and invalid-input smoke tests.
6. Publishing the tested image to GHCR and AWS ECR.
7. Deployment to EC2 using AWS Systems Manager.
8. Post-deployment health and model-version verification.

The EC2 deployment script preserves the previous container
and implements rollback logic if the new container fails its
health check.

The deployed model version is explicitly selected in the
CD workflow. A newly registered candidate is not deployed
automatically.

GitHub Actions uses restricted IAM roles instead of storing
permanent AWS access keys or an SSH private key.

## Streamlit Dashboard

The dashboard provides three main views:

### Fraud Prediction

- Editable synthetic model inputs.
- Fraud risk score and classification.
- Model version and API health.
- Local or AWS API connection.

### Drift Monitoring

- PSI feature comparisons.
- Drift status and affected features.
- Different monitoring data sources.

### Model Retraining

- Champion and candidate comparison.
- Evaluation metrics.
- Promotion gate decision and failed checks.

The dashboard runs locally and can communicate with the
EC2-hosted API through an SSH tunnel.

Monitoring and retraining views display saved local reports,
not a live cloud monitoring stream.

## Project Structure

```text
bank-fraud-drift-guard/
├── .github/workflows/
│   ├── ci.yml
│   ├── cd.yml
│   └── dvc-remote.yml
├── artifacts/
│   ├── stage2b.dvc
│   └── releases/
│       └── v3.dvc
├── data/
│   ├── raw/
│   └── processed/
├── dashboard/
│   ├── app.py
│   ├── requirements.txt
│   └── requirements-lock.txt
├── docker/
│   ├── Dockerfile
│   └── requirements-api.txt
├── reports/
│   └── final_test_v3.json
├── scripts/
│   ├── smoke_api.py
│   ├── final_evaluate.py
│   ├── run_ct_scheduled.cmd
│   ├── deploy_ec2.sh
│   └── bankfraud-deploy-document.json
├── src/
│   ├── config.py
│   ├── data/
│   ├── notebooks/
│   ├── train/
│   ├── monitor/
│   ├── retrain/
│   └── serve/
├── tests/
├── requirements.txt
├── requirements-ci.txt
├── requirements-dvc.txt
├── Makefile
└── README.md
```

Large data files and trained model artifacts are managed
through DVC rather than ordinary Git commits.

Generated monitoring reports and MLflow database files
remain local.

## Local Setup

These instructions use Windows PowerShell. The core project
was developed with Python 3.15.2, with separate Python
environments for monitoring and the dashboard.

### 1. Clone Repository

```powershell
git clone https://github.com/jay007i/bank-fraud-drift-guard.git
cd bank-fraud-drift-guard
```

### 2. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
```

Install the full requirements.txt when reproducing model
development and training.

### 3. Restore DVC Artifacts

Create a separate DVC environment:

```powershell
python -m venv .venv-dvc
.\.venv-dvc\Scripts\python.exe -m pip install -r requirements-dvc.txt
```

With authorized AWS access to the configured private DVC remote:

```powershell
.\.venv-dvc\Scripts\dvc.exe pull artifacts/stage2b.dvc artifacts/releases/v3.dvc
```

The original S3 remote is private. External users must obtain
authorized artifact access or reproduce the models from the
original BAF dataset using the training notebook.

### 4. Start the Approved Model API

```powershell
$env:MODEL_SOURCE = "pickle"
$env:MODEL_BUNDLE_DIR = (Resolve-Path "artifacts/releases/v3").Path

.\.venv\Scripts\python.exe -m uvicorn src.serve.app:app --host 127.0.0.1 --port 8000
```

Swagger UI:
http://127.0.0.1:8000/docs

Health endpoint:
http://127.0.0.1:8000/health

### 5. Test the API

In another terminal:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_api.py --version 3
```

### 6. Start Streamlit

Create a compatible Python environment for the dashboard
and install its locked dependencies.

```powershell
python -m venv .venv-ui
.\.venv-ui\Scripts\python.exe -m pip install -r dashboard/requirements-lock.txt
.\.venv-ui\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Dashboard:
http://127.0.0.1:8501

Select Local FastAPI in the sidebar for local prediction.

## Project Commands

Run the following commands from the project root using the
appropriate configured environment.

| Command | Purpose |
|---|---|
| python -m src.data.prepare | Validate and split the original dataset |
| python -m src.train.train_champion | Train the Stage 2A baseline |
| python -m src.train.register_stage2b | Register completed Stage 2B models |
| python -m src.monitor.drift_report --source variant | Generate drift report |
| python -m src.retrain.run_ct --dry-run | Check retraining conditions |
| python -m src.retrain.run_ct | Execute continuous training |
| python -m src.retrain.model_release status | Check MLflow aliases |
| python -m src.retrain.model_release export | Export the current champion |
| python -m scripts.final_evaluate | Evaluate the reserved test dataset |
| python -m pytest -q | Run unit tests |

Training, monitoring and retraining require the relevant DVC
datasets. Registry-dependent commands also require an
initialized local MLflow registry and its model artifacts.

Model version numbers may differ in a new MLflow registry.

## Testing

The project includes 11 Python unit tests covering configuration,
data preparation, monitoring and model release logic.

Additional integration checks verify:

- API readiness.
- Correct model version.
- Valid fraud prediction.
- Invalid request rejection.
- Artifact checksums.
- Docker container startup.
- Cloud service health.

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| Imbalanced fraud data | Average precision, recall and precision-based evaluation |
| Slow model tuning | Reduced tuning sample and efficient boosting models |
| Notebook session resets | Checkpoint and resume-based training workflow |
| Temporal leakage | Chronological training, validation and test splits |
| Candidate precision degradation | Promotion gate retaining the existing champion |
| Duplicate retraining | SHA256 dataset fingerprint |
| API startup connection resets | Retrying smoke tests during startup |
| AWS OIDC authorization errors | Exact repository and branch trust conditions |
| GHCR publishing permissions | Repository-specific package access |
| EC2 SSH timeouts | Network troubleshooting and IP-restricted security rules |
| Windows PEM permissions | Restricting private key file access |
| Deployment failure risk | Health verification and previous-container rollback logic |

## Limitations and Future Improvements

- The project uses synthetic data rather than a live banking
  system.
- Precision remains low and false positives require human review.
- Model scores are not necessarily calibrated probabilities.
- PSI identifies distribution changes, not confirmed model
  performance degradation.
- The local CT scheduler depends on host availability.
- Cloud prediction logs are not automatically synchronized
  with the local monitoring pipeline.
- Deployment uses a single EC2 instance and may experience
  brief downtime during container replacement.
- Automatic promotion, centralized MLflow storage, fairness
  analysis and high-availability serving are future improvements.
- The API is designed for a restricted-access demonstration,
  not a publicly exposed production banking endpoint.

## Dataset Attribution

Feedzai Research — Bank Account Fraud (BAF) Dataset Suite.

Paper: Turning the Tables: Biased, Imbalanced, Dynamic Tabular
Datasets for ML Evaluation (NeurIPS 2022).

https://github.com/feedzai/bank-account-fraud

The dataset datasheet specifies the CC BY-NC-ND 4.0 license.
Raw datasets and derived dataset artifacts are not publicly
distributed through this repository.

## Disclaimer

This project is an educational MLOps portfolio demonstration.
It is not intended for automated real-world banking decisions.

## Author

Jay Kumbhani

GitHub: https://github.com/jay007i