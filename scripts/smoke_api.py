import argparse
import json
import math
import time

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


ROOT = Path(__file__).resolve().parents[1]


def get_json(url, payload=None):

    data = None if payload is None else json.dumps(payload).encode()

    request = Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"}
    )

    with urlopen(request, timeout=5) as response:
        return json.load(response)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000"
    )

    parser.add_argument("--version", required=True)

    args = parser.parse_args()

    url = args.url.rstrip("/")

    stage2b = ROOT / "artifacts" / "stage2b"

    contract = json.loads(
        (stage2b / "feature_contract.json").read_text()
    )

    sample = json.loads(
        (stage2b / "sample_request.json").read_text()
    )

    manifest = json.loads(
        (
            ROOT / "artifacts" / "releases"
            / ("v" + args.version)
            / "manifest.json"
        ).read_text()
    )

    # Wait for the API to become ready
    for attempt in range(60):

        try:
            health = get_json(url + "/health")
            break

        except (URLError, TimeoutError, ConnectionError) as error:

            if attempt == 59:
                raise RuntimeError(
                    "API did not become ready"
                )

            time.sleep(1)

    # Check health endpoint
    assert health["status"] == "ready"

    assert health["model_version"] == args.version

    assert health["source"] == "pickle"

    assert health["feature_count"] == len(
        contract["features"]
    )

    # Test prediction endpoint
    result = get_json(
        url + "/predict",
        sample
    )

    score = float(result["fraud_score"])

    assert math.isfinite(score) and 0 <= score <= 1

    assert result["model_version"] == args.version

    assert result["threshold"] == manifest["threshold"]

    assert result["prediction"] == int(
        score >= manifest["threshold"]
    )

    # Test invalid request
    try:

        get_json(url + "/predict", {})

    except HTTPError as error:

        assert error.code == 422

    else:

        raise AssertionError(
            "Invalid input should return HTTP 422"
        )

    print("Health:", json.dumps(health))
    print("Prediction:", json.dumps(result))

    print("Smoke test passed")


if __name__ == "__main__":
    main()