#!/usr/bin/env bash
# Deploy a published serving image on DEI VM2.
# Usage: bash deploy_vm2.sh <40-character-commit-sha>
#
# This script must run in /home/mlops/flight-delay,
# alongside compose.vm2.yml and .env.

set -Eeuo pipefail

DEPLOY_DIR="${DEPLOY_DIR:-/home/mlops/flight-delay}"
COMPOSE_FILE="${COMPOSE_FILE:-compose.vm2.yml}"
HEALTH_URL="${HEALTH_URL:-http://localhost:8080/health}"
HEALTH_RETRIES="${HEALTH_RETRIES:-30}"
HEALTH_DELAY="${HEALTH_DELAY:-2}"
IMAGE="ghcr.io/samuelcrespo22/laia_project_group_12-serving"

TARGET_TAG="${1:-}"

log() {
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"
}

# Only accept full Git commit SHA values.
if [[ ! "$TARGET_TAG" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Usage: $0 <40-character-commit-sha>" >&2
    exit 2
fi

cd "$DEPLOY_DIR"
STATE_FILE=".deploy-image.previous"

# Share the lock used by deploy_model.sh.
exec 9> .deploy.lock
if ! flock -w "${LOCK_TIMEOUT:-120}" 9; then
    log "Another deployment is running. Aborting."
    exit 1
fi

# Read only the variables required for deployment.
read_env_value() {
    local key="$1"
    sed -n "s/^${key}=//p" .env | tail -n 1
}

PREVIOUS_TAG="$(read_env_value IMAGE_TAG)"
EXPECTED_MODEL_VERSION="$(read_env_value MODEL_VERSION)"

if [[ -z "$PREVIOUS_TAG" ]]; then
    log "ERROR: IMAGE_TAG is missing from .env"
    exit 1
fi

log "Current image: $PREVIOUS_TAG"
log "Requested image: $TARGET_TAG"
log "Expected model version: ${EXPECTED_MODEL_VERSION:-unknown}"

# Update IMAGE_TAG without exposing or changing other .env values.
set_image_tag() {
    python3 - "$1" <<'PY'
import os
import pathlib
import re
import stat
import sys
import tempfile

path = pathlib.Path(".env")
new_tag = sys.argv[1]
original = path.read_text()
updated, count = re.subn(
    r"^IMAGE_TAG=.*$",
    f"IMAGE_TAG={new_tag}",
    original,
    flags=re.MULTILINE,
)

if count != 1:
    raise SystemExit("Expected exactly one IMAGE_TAG in .env")

fd, temp_path = tempfile.mkstemp(
    prefix=".env.",
    dir=str(path.parent),
)
try:
    os.fchmod(fd, stat.S_IMODE(path.stat().st_mode))
    with os.fdopen(fd, "w") as output:
        output.write(updated)
    os.replace(temp_path, path)
except BaseException:
    if os.path.exists(temp_path):
        os.unlink(temp_path)
    raise
PY
}
DEPLOYMENT_ACTIVE=0

rollback_on_interrupt() {
    local signal="$1"

    trap - INT TERM

    log "Received $signal during deployment."

    if [[ "$DEPLOYMENT_ACTIVE" -eq 1 ]]; then
        log "Attempting rollback after interruption..."

        if set_image_tag "$PREVIOUS_TAG" &&
           docker compose -f "$COMPOSE_FILE" \
               up -d --no-deps --force-recreate api &&
           check_running_image "$PREVIOUS_TAG" &&
           check_health; then
            rm -f "$STATE_FILE"
            log "Rollback after interruption succeeded."
        else
            log "CRITICAL: rollback after interruption failed."
        fi
    fi

    exit 1
}

trap 'rollback_on_interrupt SIGINT' INT
trap 'rollback_on_interrupt SIGTERM' TERM
rollback_on_error() {
    local original_status=$?

    trap - ERR

    if [[ "$DEPLOYMENT_ACTIVE" -eq 1 ]]; then
        log "Unexpected deployment error. Attempting rollback..."

        if set_image_tag "$PREVIOUS_TAG" &&
           docker compose -f "$COMPOSE_FILE" \
               up -d --no-deps --force-recreate api &&
           check_running_image "$PREVIOUS_TAG" &&
           check_health; then
            rm -f "$STATE_FILE"
            log "Rollback after unexpected error succeeded."
        else
            log "CRITICAL: rollback after unexpected error failed."
        fi
    fi

    exit "$original_status"
}

trap rollback_on_error ERR


check_running_image() {
    local expected_tag="$1"
    local container_id running_image

    container_id=$(docker compose -f "$COMPOSE_FILE" ps -q api) || return 1

    if [[ -z "$container_id" ]]; then
        return 1
    fi

    running_image=$(docker inspect \
        --format '{{.Config.Image}}' "$container_id") || return 1

    [[ "$running_image" == "$IMAGE:$expected_tag" ]]
}

# Confirm the API response and the model version.
check_health() {
    local attempt

    for ((attempt = 1; attempt <= HEALTH_RETRIES; attempt++)); do
        if curl -fsS --max-time 5 "$HEALTH_URL" 2>/dev/null |
            python3 -c '
import json
import sys

try:
    data = json.load(sys.stdin)
    expected = sys.argv[1]
    actual = str(data.get("model", {}).get("version", ""))
    valid = data.get("status") == "ok"
    valid = valid and actual == expected
    sys.exit(0 if valid else 1)
except (ValueError, TypeError):
    sys.exit(1)
' "${EXPECTED_MODEL_VERSION:-unknown}"; then
            return 0
        fi

        sleep "$HEALTH_DELAY"
    done

    return 1
}


# Recover a deployment that was interrupted in a previous execution.
recover_interrupted_deployment() {
    [[ -f "$STATE_FILE" ]] || return 0

    local saved_tag current_tag
    saved_tag=$(cat "$STATE_FILE")

    if [[ ! "$saved_tag" =~ ^[0-9a-f]{40}$ ]]; then
        log "CRITICAL: invalid saved image tag."
        return 1
    fi

    current_tag=$(read_env_value IMAGE_TAG)

    log "Found an unfinished deployment."

    # The deployment may have succeeded before the interruption.
    # If the previous image is still configured and healthy,
    # no replacement needs to be performed.
    if [[ "$current_tag" == "$saved_tag" ]] &&
    check_running_image "$saved_tag" &&
    check_health; then
        log "Previous image is still healthy. Clearing pending state."
        rm -f "$STATE_FILE"
        return 0
    fi

    # If a different image was installed successfully before the
    # interruption, accept it only after checking image and health.
    if [[ "$current_tag" != "$saved_tag" ]] &&
    [[ "$current_tag" =~ ^[0-9a-f]{40}$ ]] &&
    check_running_image "$current_tag" &&
    check_health; then
        log "New image is healthy. Clearing pending state."
        rm -f "$STATE_FILE"
        return 0
    fi

    log "Restoring previous image: $saved_tag"

    if ! set_image_tag "$saved_tag"; then
        log "CRITICAL: could not restore IMAGE_TAG."
        return 1
    fi

    if docker compose -f "$COMPOSE_FILE" \
           up -d --no-deps --force-recreate api &&
       check_running_image "$saved_tag" &&
       check_health; then

        rm -f "$STATE_FILE"
        log "Interrupted deployment recovered successfully."
        return 0
    fi

    log "CRITICAL: recovery failed. State file preserved."
    return 1
}

# Recover any unfinished deployment before starting another.
recover_interrupted_deployment

# The .env may have changed during recovery.
PREVIOUS_TAG="$(read_env_value IMAGE_TAG)"


# Avoid unnecessary replacement of an already deployed version.
if [[ "$TARGET_TAG" == "$PREVIOUS_TAG" ]]; then
    log "Image tag already configured; checking health."
    check_health
    exit $?
fi


log "Pulling new image..."
docker pull "$IMAGE:$TARGET_TAG"

# In automated deployments, verify that the requested commit is
# still the latest commit on main before changing the running API.
# Manual deployments and rollbacks do not require this check.
if [[ "${VERIFY_MAIN_HEAD:-false}" == "true" ]]; then
    log "Checking latest commit on main before deployment..."

    MAIN_HEAD=$(git ls-remote \
        https://github.com/SamuelCrespo22/laia_project_group_12.git \
        refs/heads/main | awk '{print $1}')

    if [[ ! "$MAIN_HEAD" =~ ^[0-9a-f]{40}$ ]]; then
        log "ERROR: Could not verify the latest commit on main."
        exit 1
    fi

    if [[ "$TARGET_TAG" != "$MAIN_HEAD" ]]; then
        log "Skipping outdated deployment."
        log "Requested: $TARGET_TAG"
        log "Latest main: $MAIN_HEAD"
        exit 0
    fi

    log "Commit is still the latest on main."
fi

log "Recording previous image for recovery..."


STATE_TMP=$(mktemp "${STATE_FILE}.XXXXXX")
printf '%s\n' "$PREVIOUS_TAG" > "$STATE_TMP"
mv -f "$STATE_TMP" "$STATE_FILE"

log "Updating IMAGE_TAG..."
DEPLOYMENT_ACTIVE=1
set_image_tag "$TARGET_TAG"

log "Recreating API only..."
if docker compose -f "$COMPOSE_FILE" \
        up -d --no-deps --force-recreate api &&
        check_running_image "$TARGET_TAG" &&
        check_health; then

    rm -f "$STATE_FILE"
    DEPLOYMENT_ACTIVE=0
    log "Deployment succeeded: $TARGET_TAG"
    exit 0
fi

log "Deployment failed. Starting rollback..."

set_image_tag "$PREVIOUS_TAG"

if docker compose -f "$COMPOSE_FILE" \
        up -d --no-deps --force-recreate api &&
        check_running_image "$PREVIOUS_TAG" &&
        check_health; then

    rm -f "$STATE_FILE"
    log "Rollback succeeded: $PREVIOUS_TAG"
else
    log "CRITICAL: rollback could not restore a healthy API."
fi
DEPLOYMENT_ACTIVE=0
exit 1
