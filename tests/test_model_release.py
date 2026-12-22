import json

from types import SimpleNamespace
from unittest.mock import Mock

from src.retrain import model_release as release
from src.retrain.evaluate import promotion_gate


def fake_client():

    client = Mock()
    state = {"champion": 3}

    client.get_registered_model.side_effect = (
        lambda name: SimpleNamespace(
            aliases=state.copy()
        )
    )

    client.set_registered_model_alias.side_effect = (
        lambda name, alias, version:
            state.update({alias: int(version)})
    )

    client.delete_registered_model_alias.side_effect = (
        lambda name, alias: state.pop(alias)
    )

    return client, state


def test_rejected_candidate():

    client, state = fake_client()

    client.get_model_version.return_value = SimpleNamespace(
        status="READY",
        tags={"stage5_gate_passed": "false"}
    )

    assert release.promote(
        client, "5"
    ).startswith("REJECTED")

    assert state == {"champion": 3}


def test_promote_and_rollback(tmp_path, monkeypatch):

    client, state = fake_client()

    client.get_model_version.return_value = SimpleNamespace(
        status="READY",
        tags={"stage5_gate_passed": "true"},
        run_id="test-run"
    )

    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(tags={"gate_passed": "true"})
    )

    old_metrics = {
        "average_precision": 0.16,
        "roc_auc": 0.88,
        "recall": 0.72,
        "precision": 0.06
    }

    new_metrics = {
        "average_precision": 0.18,
        "roc_auc": 0.89,
        "recall": 0.75,
        "precision": 0.065
    }

    old = {
        s: {
            "all": old_metrics,
            "risky": old_metrics
        }
        for s in ("variant", "base")
    }

    new = {
        s: {
            "all": new_metrics,
            "risky": new_metrics
        }
        for s in ("variant", "base")
    }

    report = {
        "run_id": "test-run",
        "champion_version": "3",
        "candidate_version": "9",
        "threshold": 0.5,
        "champion": old,
        "candidate": new,
        "gate": promotion_gate(old, new)
    }

    path = tmp_path / "comparison.json"

    path.write_text(json.dumps(report))

    client.download_artifacts.return_value = str(path)

    monkeypatch.setattr(
        release,
        "verified_model",
        lambda version: None
    )

    assert release.promote(
        client, "9"
    ).startswith("PROMOTED")

    assert state == {
        "champion": 9,
        "previous_champion": 3
    }

    assert release.rollback(
        client
    ).startswith("ROLLED BACK")

    assert state == {"champion": 3}


def test_no_previous_champion():

    client, state = fake_client()

    assert release.rollback(
        client
    ).startswith("No previous")

    assert state == {"champion": 3}