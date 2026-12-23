#!/usr/bin/env bash

set -euo pipefail

REGION="eu-north-1"

REGISTRY="521124646517.dkr.ecr.eu-north-1.amazonaws.com"

REPO="bank-fraud-drift-guard"

DIGEST="${1:-}"
VERSION="${2:-}"

CURRENT="bank-fraud-api"
BACKUP="bank-fraud-api-previous"

# Validate deployment inputs
[[ "$DIGEST" =~ ^sha256:[a-f0-9]{64}$ ]]
[[ "$VERSION" =~ ^[1-9][0-9]*$ ]]

IMAGE="$REGISTRY/$REPO@$DIGEST"

# Prevent simultaneous deployments
exec 9>/run/lock/baf-deploy.lock
flock -n 9

CONFIG=$(mktemp -d)

SWAPPED=0

# Restore old container if deployment fails
cleanup() {

    STATUS=$?

    if [[ "$STATUS" != "0" && "$SWAPPED" == "1" ]]; then

        echo "Deployment failed. Restoring previous container."

        docker logs --tail 40 "$CURRENT" || true

        docker rm -f "$CURRENT" || true

        if docker rename "$BACKUP" "$CURRENT" &&
           docker start "$CURRENT"; then

            echo "Previous container restarted."

        else

            echo "ERROR: Automatic rollback failed."

        fi

    fi

    docker --config "$CONFIG" logout "$REGISTRY" || true

    rm -f "$CONFIG/config.json"

    rmdir "$CONFIG" || true

    exit "$STATUS"
}

trap cleanup EXIT

# Confirm existing container is running
[[ "$(docker inspect -f '{{.State.Running}}' "$CURRENT")" == "true" ]]

# Authenticate using EC2 IAM credentials
/snap/bin/aws ecr get-login-password --region "$REGION" \
    | docker --config "$CONFIG" login \
        --username AWS \
        --password-stdin "$REGISTRY"

# Download the exact approved image
docker --config "$CONFIG" pull "$IMAGE"

# Remove older stopped backup, if present
if docker inspect "$BACKUP" >/dev/null 2>&1; then

    docker rm "$BACKUP"

fi

# Preserve current container
docker stop "$CURRENT"

if ! docker rename "$CURRENT" "$BACKUP"; then

    docker start "$CURRENT"
    exit 1

fi

SWAPPED=1

# Start new container
docker run -d \
    --name "$CURRENT" \
    --restart unless-stopped \
    -p 127.0.0.1:8000:8000 \
    -v baf-reports:/app/reports \
    "$IMAGE"

# Verify health and model version
for attempt in $(seq 1 60); do

    if curl -fsS --max-time 3 \
        http://127.0.0.1:8000/health \
        | python3 -c '
import json
import sys

h = json.load(sys.stdin)

assert h["status"] == "ready"
assert h["model_version"] == sys.argv[1]
assert h["source"] == "pickle"
assert h["feature_count"] == 29
' "$VERSION" 2>/dev/null; then

        echo "Deployment successful: model v$VERSION"

        SWAPPED=0

        exit 0

    fi

    sleep 2

done

echo "New API failed health verification."

exit 1