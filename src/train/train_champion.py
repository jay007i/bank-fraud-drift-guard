"""Stage 2: train baseline champion, log to MLflow, register alias 'champion'.

Run:
  export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
  python -m src.train.train_champion

Optional smoke test for low RAM:
  python -m src.train.train_champion --sample 100000
"""
import argparse
import json
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    recall_score, precision_score, f1_score,
)

from src.config import (
    DATA_PROCESSED, REPORTS, ARTIFACTS,
    MODEL_NAME, EXPERIMENT_NAME, CHAMPION_ALIAS,
    TARGET_COL, CAT_COLS, NUM_COLS, FEATURES,
    MIN_RECALL,
)


def load_splits(sample: int | None = None):
    train = pd.read_parquet(DATA_PROCESSED / "train_v1.parquet")
    val = pd.read_parquet(DATA_PROCESSED / "val_v1.parquet")

    if sample:
        train = train.sample(min(sample, len(train)), random_state=42)
        val = val.sample(min(sample // 2, len(val)), random_state=42)

    # Low-RAM: downcast numerics, categoricals to category
    for c in NUM_COLS:
        train[c] = pd.to_numeric(train[c], downcast="float")
        val[c] = pd.to_numeric(val[c], downcast="float")
    for c in CAT_COLS:
        train[c] = train[c].astype("category")
        val[c] = val[c].astype("category")

    return train, val


def build_pipeline():
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ],
        remainder="drop",
    )
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline([("prep", pre), ("clf", clf)])


def risky_mask(df: pd.DataFrame) -> pd.Series:
    # Risky slice: foreign request OR high credit risk OR high velocity
    return (
        (df["foreign_request"] == 1)
        | (df["credit_risk_score"] > df["credit_risk_score"].quantile(0.9))
        | (df["velocity_24h"] > df["velocity_24h"].quantile(0.9))
    )


def evaluate(pipe, X, y, threshold=0.5):
    prob = pipe.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": threshold,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="Rows for smoke test")
    args = parser.parse_args()

    train, val = load_splits(args.sample)
    X_train, y_train = train[FEATURES], train[TARGET_COL]
    X_val, y_val = val[FEATURES], val[TARGET_COL]

    pipe = build_pipeline()

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name="stage2-champion") as run:
        pipe.fit(X_train, y_train)

        val_metrics = evaluate(pipe, X_val, y_val)
        mask = risky_mask(val)
        risky_metrics = evaluate(pipe, X_val[mask], y_val[mask]) if mask.sum() > 50 else None

        mlflow.log_params({
            "model": "HistGradientBoostingClassifier",
            "max_iter": 200,
            "learning_rate": 0.08,
            "max_depth": 6,
            "sample_rows": args.sample or "full",
            "train_rows": len(train),
            "val_rows": len(val),
        })
        mlflow.log_metrics(val_metrics)
        if risky_metrics:
            mlflow.log_metrics({f"risky_{k}": v for k, v in risky_metrics.items() if k != "threshold"})

        TRUSTED = [
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        ]

        info = mlflow.sklearn.log_model(
            pipe,
            name="model",                       # fixes the deprecation warning too
            skops_trusted_types=TRUSTED,
        )
        mv = mlflow.register_model(info.model_uri, MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, mv.version)

        # Local fallback pickle for low-RAM serving later
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, ARTIFACTS / "champion_v1.pkl")

        report = {
            "run_id": run.info.run_id,
            "model_name": MODEL_NAME,
            "version": mv.version,
            "alias": CHAMPION_ALIAS,
            "val_metrics": val_metrics,
            "risky_metrics": risky_metrics,
            "train_rows": len(train),
            "val_rows": len(val),
        }
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / "stage2_metrics.json").write_text(json.dumps(report, indent=2))

        print(json.dumps(report, indent=2))
        if val_metrics["recall"] < MIN_RECALL:
            print(f"WARNING: recall {val_metrics['recall']:.3f} < floor {MIN_RECALL}")


if __name__ == "__main__":
    main()