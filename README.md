# Bank Fraud Drift Guard

**End-to-end MLOps for bank account fraud detection, data drift monitoring, controlled retraining and AWS cloud deployment.**

[Live Streamlit demo](https://jay-bank-fraud.duckdns.org/) · [Source code](https://github.com/jay007i/bank-fraud-drift-guard) · [Training notebook](src/notebooks/02_stage2b_bakeoff.ipynb) · [Final evaluation](reports/final_test_v3.json)

Built by **Jay Kumbhani**.

## Live demo

**https://jay-bank-fraud.duckdns.org/**

Open the deployed Streamlit dashboard to explore fraud predictions, feature drift, and champion-versus-candidate model results. The dashboard sends prediction requests to the FastAPI model service running on AWS EC2.

Use the supplied example inputs or synthetic values only. This is an educational portfolio project, not a real banking service. The monitoring and retraining views display saved reports, rather than a live bank data feed. Availability depends on the EC2 instance and its public hostname.

## Problem and solution

A fraud detection model can become less reliable when customer behavior or input distributions change. This project goes beyond training a classifier: it monitors input drift, evaluates retrained models, protects the existing model from unsafe replacement, and deploys approved versions through an automated CI/CD pipeline.

- Compare five machine learning models using chronological cross-validation and hyperparameter tuning.
- Track experiments and model versions with MLflow; version datasets and artifacts using DVC and AWS S3.
- Serve a 29-feature LightGBM model through FastAPI and Docker.
- Detect feature drift with Population Stability Index (PSI) and optional Evidently reports.
- Retrain candidates when drift is detected; reject candidates that fail the promotion gate.
- Build, test, publish and deploy approved model releases with GitHub Actions, ECR and AWS Systems Manager.
- Provide a public HTTPS Streamlit interface for predictions and evaluation reports.

## Final model performance

The approved champion is **LightGBM, version 3** in the original MLflow registry. Evaluation used the reserved month-7 test set of **96,843 applications**, including 1,428 fraudulent applications (1.47%). The decision threshold was fixed at 0.50.

| Metric | Held-out test result |
|---|---:|
| ROC-AUC | **0.8963** |
| Average precision (AP) | **0.2176** |
| Recall | **74.79%** |
| Precision | 8.18% |
| F1 score | 0.1475 |
| Risky-group recall | 86.07% |
| False-positive rate | 12.57% |

| Actual / predicted | Not flagged | Flagged |
|---|---:|---:|
| Genuine | 83,426 | 11,989 |
| Fraudulent | 360 | 1,068 |

The model caught **1,068 of 1,428 fraud cases** on this synthetic test set. Low precision means that many genuine applications were also flagged; the score should support human review, not automatically reject applications.

## System architecture

```mermaid
flowchart TD
    A["BAF Base and Variant I"] --> B["Data validation and temporal split"]
    B --> C["Model training, CV and tuning"]
    C --> D["MLflow registry"]
    D --> E["Approved champion release"]
    A <-->|"DVC versioning"| S["Private AWS S3"]
    E --> S
    S --> F["GitHub Actions: tests, artifact verification"]
    F --> G["Docker build and API smoke tests"]
    G --> H["GHCR"]
    G --> I["AWS ECR"]
    I --> J["AWS SSM deployment"]
    J --> K["EC2: FastAPI Docker container"]
    U["Public HTTPS visitor"] --> R["EC2: Caddy reverse proxy"]
    R --> L["EC2: Streamlit dashboard"]
    L -->|"Internal API requests"| K
    B --> M["PSI drift monitoring"]
    M --> N{"Significant drift?"}
    N -->|No| O["Retain champion"]
    N -->|Yes| P["Train candidate"]
    P --> Q{"Promotion gate passed?"}
    Q -->|No| O
    Q -->|Yes| T["Manual approval and export"]
    T --> E
```

The FastAPI service and Streamlit server listen on loopback inside EC2. Caddy exposes the HTTPS dashboard; the underlying API and MLflow registry are not directly public. Backend deployment is automated, while the hosted dashboard is configured separately.

## Dataset and model development

The [Bank Account Fraud (BAF) Dataset Suite](https://github.com/feedzai/bank-account-fraud) from Feedzai Research is a synthetic benchmark for bank account opening fraud.

- **Base.csv:** model development and chronological evaluation.
- **Variant_I.csv:** distribution-shift and retraining experiments.
- **29 model inputs:** defined in the feature contract; the fraud label is the target.

| Base split | Months | Rows |
|---|---|---:|
| Training | 0-4 | 675,666 |
| Validation | 5-6 | 227,491 |
| Final test | 7 | 96,843 |
| **Total** | **0-7** | **1,000,000** |

The chronological split keeps future observations out of initial training and tuning. The final month is reserved for final evaluation.

### Model comparison

The training notebook compares five classifiers using time-aware cross-validation. FAST mode uses 100,000 training rows for tuning, then refits on the complete training split. The reported comparison was run on CPU; the notebook also supports optional GPU acceleration for compatible boosting libraries on Kaggle.

| Model | Validation AP | Validation ROC-AUC | Recall at 0.50 |
|---|---:|---:|---:|
| **LightGBM** | **0.1839** | **0.8936** | 76.06% |
| Histogram Gradient Boosting | 0.1832 | 0.8928 | 76.97% |
| XGBoost | 0.1820 | 0.8934 | 76.86% |
| Logistic Regression | 0.1536 | 0.8820 | 73.33% |
| Random Forest | 0.1324 | 0.8756 | 45.99% |

LightGBM was selected primarily for its validation average precision. Histogram Gradient Boosting was retained as a challenger. Average precision is especially useful for this imbalanced classification problem; it is not the same as trapezoidal PR-AUC.

## Drift monitoring

PSI compares feature distributions between reference and current data. The project uses these thresholds:

| PSI | Status |
|---|---|
| Below 0.10 | Stable |
| 0.10 to below 0.25 | Watch |
| 0.25 or higher | Drift |

Comparing Base training months 0-4 with Variant I months 5-6 detected four drifted features, using 20,000 rows from each dataset.

| Feature | PSI | Status |
|---|---:|---|
| velocity_4w | 3.7874 | Drift |
| velocity_24h | 1.1258 | Drift |
| velocity_6h | 0.6099 | Drift |
| zip_count_4w | 0.2581 | Drift |

The month-matched Base versus Variant I comparison (months 5-6) had a maximum PSI of **0.0446**, classified as stable. This suggests that time-related distribution changes contributed substantially to the observed drift. PSI alone does not prove that predictive performance has declined.

## Continuous training and promotion gate

The CT pipeline generates drift reports, checks whether retraining is needed, fingerprints data with SHA-256 to avoid duplicate training, trains a candidate on labeled data, and evaluates it against the existing champion. Candidate metrics and model versions are recorded in MLflow.

The latest retraining run used **794,988 training rows**, with separate month-6 Base and Variant I evaluation sets.

| Metric | Champion v3 | Candidate v6 |
|---|---:|---:|
| Variant I AP | 0.1577 | 0.1634 |
| Variant I ROC-AUC | 0.8792 | 0.8819 |
| Variant I recall | 71.17% | 78.00% |
| Variant I precision | 6.50% | 5.58% |
| Base AP | 0.1794 | 0.1788 |
| Base recall | 77.72% | 82.83% |
| Base precision | 6.39% | 5.49% |

**Result: candidate v6 was rejected. Champion v3 remains approved.** Although the candidate improved recall and Variant I AP, it failed precision-retention checks on both evaluation sets.

The promotion policy requires all gate conditions to pass before manual approval and export. The Windows Task Scheduler runs CT locally when the host is available; it is not an always-on cloud training service. A newly registered model is never deployed merely because its version number is higher.

## CI/CD and AWS deployment

1. GitHub Actions runs Python unit tests (11 passing in the verified project run).
2. OIDC provides temporary AWS credentials; DVC restores the private S3 model artifacts.
3. Release checksums are verified, and a Docker image is built for the approved version.
4. API smoke tests verify readiness, model version, a valid prediction and invalid-input rejection.
5. The tested image is published to GHCR and AWS ECR.
6. AWS Systems Manager deploys the exact ECR image digest to EC2.
7. The deployment script checks readiness and preserves the previous container for rollback if deployment health checks fail.

The workflow explicitly selects model v3. IAM roles provide restricted cloud access without storing permanent AWS access keys in GitHub Actions. The public Streamlit dashboard is served through Caddy over HTTPS using the DuckDNS hostname.

## Technology stack

| Area | Tools |
|---|---|
| Programming and data | Python, pandas, NumPy, PyArrow |
| Machine learning | LightGBM, scikit-learn, XGBoost |
| Experiment tracking | MLflow |
| Version control | Git, GitHub, DVC |
| API and application | FastAPI, Pydantic, Uvicorn, Streamlit |
| Monitoring and CT | PSI, Evidently, Windows Task Scheduler |
| Containers and tests | Docker, pytest, API smoke tests |
| CI/CD | GitHub Actions, GHCR |
| Cloud | AWS S3, IAM, OIDC, ECR, EC2, Systems Manager |
| Public web serving | Caddy, HTTPS, DuckDNS |

## Repository guide

| Path | Purpose |
|---|---|
| `src/config.py` | Shared project paths and configuration |
| `src/data/` | Load, validate and split data |
| `src/notebooks/02_stage2b_bakeoff.ipynb` | Five-model training, CV, tuning and artifact export |
| `src/train/` | Baseline training and Stage 2B model registration |
| `src/serve/app.py` | FastAPI prediction and health endpoints |
| `src/monitor/psi.py` | Numerical and categorical PSI calculations |
| `src/monitor/drift_report.py` | Drift comparisons and report generation |
| `src/retrain/train_candidate.py` | Candidate training and MLflow registration |
| `src/retrain/evaluate.py` | Model comparison and promotion criteria |
| `src/retrain/run_ct.py` | CT orchestration and duplicate protection |
| `src/retrain/model_release.py` | Registry aliases, release export and rollback |
| `dashboard/app.py` | Streamlit prediction and report views |
| `docker/Dockerfile` | Versioned model-service container |
| `.github/workflows/` | CI, CD and DVC remote verification |
| `scripts/` | Smoke tests, evaluation, CT scheduling and EC2 deployment |
| `tests/` | Python unit tests |
| `artifacts/`, `data/` | DVC-tracked models and datasets |
| `reports/final_test_v3.json` | Recorded final held-out model evaluation |

## Run locally

These commands are for Windows PowerShell. Use Python 3.15.2 for the core API and test environment as configured by this project. The monitoring and dashboard may need their own compatible Python environments (the project used Python 3.14 for monitoring).

### 1. Clone and install

```powershell
git clone https://github.com/jay007i/bank-fraud-drift-guard.git
cd bank-fraud-drift-guard
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ci.txt
```

For training, install the appropriate dependencies from `requirements.txt` and the notebook.

### 2. Restore approved artifacts

The S3 DVC remote is private. The following requires authorized AWS access and the configured remote. External users can instead reproduce model development from the original BAF dataset and training notebook; a fresh MLflow registry may use different version numbers.

```powershell
python -m venv .venv-dvc
.\.venv-dvc\Scripts\python.exe -m pip install -r requirements-dvc.txt
.\.venv-dvc\Scripts\dvc.exe pull artifacts/stage2b.dvc artifacts/releases/v3.dvc
```

Always load model artifacts only from trusted sources.

### 3. Start FastAPI

```powershell
$env:MODEL_SOURCE = "pickle"
$env:MODEL_BUNDLE_DIR = (Resolve-Path "artifacts/releases/v3").Path
.\.venv\Scripts\python.exe -m uvicorn src.serve.app:app --host 127.0.0.1 --port 8000
```

- Health: http://127.0.0.1:8000/health
- Swagger: http://127.0.0.1:8000/docs
- Prediction: `POST /predict` validates the 29 required input features and returns the fraud score, classification, threshold and model version.

In a second terminal:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_api.py --version 3
.\.venv\Scripts\python.exe -m pytest -q
```

### 4. Start Streamlit

Create a separate environment with a Python version compatible with the dashboard lockfile.

```powershell
python -m venv .venv-ui
.\.venv-ui\Scripts\python.exe -m pip install -r dashboard/requirements-lock.txt
.\.venv-ui\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 and choose **Local FastAPI**. The alternative AWS connection uses a separately configured SSH tunnel. The hosted dashboard uses the internal cloud API directly (`BAF_HOSTED=1`).

### 5. Development and monitoring commands

Run from the repository root in the appropriate environment, with the required datasets, dependencies and MLflow registry available.

```powershell
python -m src.data.prepare
python -m src.train.train_champion
python -m src.train.register_stage2b
python -m src.monitor.drift_report --source variant
python -m src.monitor.drift_report --source variant_matched
python -m src.retrain.run_ct --dry-run
python -m src.retrain.model_release status
python -m scripts.final_evaluate
```

## Engineering challenges solved

| Challenge | Solution |
|---|---|
| Imbalanced fraud data | AP, recall and precision evaluation instead of accuracy alone |
| Slow training and Kaggle session resets | Reduced tuning sample and resumable checkpoints |
| Future data leakage | Chronological splits and reserved final test |
| Candidate precision degradation | Promotion gate retained the approved champion |
| Repeated retraining on the same dataset | Dataset fingerprint and CT state |
| API startup connection resets | Smoke-test retries |
| AWS authentication and image permissions | Exact OIDC trust conditions and scoped registry permissions |
| SSH timeouts and Windows key permissions | Network troubleshooting and restricted PEM access |
| Deployment risk | Versioned image digests, readiness checks and rollback logic |

## Limitations and next improvements

- This is a portfolio implementation evaluated on synthetic data, not production bank traffic.
- Low precision and uncalibrated scores limit direct decision use; threshold calibration and fairness evaluation are future work.
- Drift and retraining views show report snapshots. Cloud prediction logs are not automatically synchronized into the local CT pipeline.
- CT relies on predefined labeled batches, a local scheduler and a local SQLite MLflow registry.
- Single-instance deployment can experience downtime; an end-to-end failure rollback test, centralized monitoring, and high availability are future work.
- The public interface is unauthenticated and intended only for educational use. Production use would require access controls, rate limiting, privacy controls, and operational monitoring.
- EC2 running costs and hostname maintenance affect public availability.

## Dataset attribution

Feedzai Research, *Bank Account Fraud (BAF) Dataset Suite*, accompanying the paper *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation* (NeurIPS 2022).

- [Original dataset repository and documentation](https://github.com/feedzai/bank-account-fraud)
- [Dataset datasheet and license](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf) (CC BY-NC-ND 4.0 as stated in the datasheet)

Raw datasets and derived data artifacts are not publicly distributed through this project. Follow the dataset's terms when reproducing the experiments.

## Author

**Jay Kumbhani** — [GitHub](https://github.com/jay007i)

Educational MLOps portfolio project. Not intended for automated real-world banking decisions.
