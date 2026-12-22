from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    recall_score,
    precision_score
)

from src.config import (
    DEFAULT_THRESHOLD,
    MIN_AUC,
    MIN_RECALL
)


def evaluate(model, frame, features):

    y = frame["fraud_bool"]

    positive = list(model.classes_).index(1)

    scores = model.predict_proba(
        frame[features]
    )[:, positive]

    predictions = scores >= DEFAULT_THRESHOLD

    return {
        "rows": len(y),
        "fraud_count": int(y.sum()),

        "average_precision": float(
            average_precision_score(y, scores)
        ),

        "roc_auc": float(
            roc_auc_score(y, scores)
        ),

        "recall": float(
            recall_score(
                y, predictions, zero_division=0
            )
        ),

        "precision": float(
            precision_score(
                y, predictions, zero_division=0
            )
        )
    }


def evaluate_with_risk(model, frame, contract):

    limits = contract["risk_limits"]

    mask = (
        (frame["foreign_request"] == 1)
        | (
            frame["credit_risk_score"]
            >= limits["credit_risk_score"]
        )
        | (
            frame["velocity_24h"]
            >= limits["velocity_24h"]
        )
    )

    features = contract["features"]

    return {
        "all": evaluate(model, frame, features),

        "risky": evaluate(
            model, frame.loc[mask], features
        )
    }


def promotion_gate(old, new):

    checks = {
        "variant_ap_improved": (
            new["variant"]["all"]["average_precision"]
            > old["variant"]["all"]["average_precision"]
        ),

        "base_ap_retained": (
            new["base"]["all"]["average_precision"]
            >= 0.98 * old["base"]["all"]["average_precision"]
        )
    }

    for source in ("variant", "base"):

        c = new[source]["all"]
        b = old[source]["all"]

        checks[f"{source}_auc"] = (
            c["roc_auc"] >= MIN_AUC
        )

        checks[f"{source}_recall"] = (
            c["recall"] >= MIN_RECALL
        )

        checks[f"{source}_risky_recall"] = (
            new[source]["risky"]["recall"] >= MIN_RECALL
        )

        checks[f"{source}_precision_retained"] = (
            c["precision"] >= 0.90 * b["precision"]
        )

    return {
        "passed": all(checks.values()),
        "checks": checks
    }