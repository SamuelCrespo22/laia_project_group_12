#!/usr/bin/env bash
# Deploy the serving image of one commit on VM 2, with rollback.
#
#   deploy_vm2.sh <40-character commit SHA on main>
#
# Run by the deploy-vm2 job of cd.yml on the VM 2 runner. It recreates only
# the api container, so Prometheus and Grafana keep running. The new image
# must report status "ok" and the MODEL_VERSION of .env on /health, otherwise
# the previous image is restored. Shares .deploy.lock with deploy_model.sh.
set -euo pipefail
umask 077 # .env holds secrets; the rewritten copy stays private

DEPLOY_DIR=${DEPLOY_DIR:-/home/mlops/flight-delay}
COMPOSE_FILE=compose.vm2.yml
IMAGE=ghcr.io/samuelcrespo22/laia_project_group_12-serving
HEALTH_URL=${HEALTH_URL:-http://localhost:8080/health}
HEALTH_RETRIES=${HEALTH_RETRIES:-30}
HEALTH_DELAY=${HEALTH_DELAY:-2}
STATE_FILE=.deploy-image.previous # last good tag while a deployment runs

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
env_value() { sed -n "s/^$1=//p" .env | tail -n 1; }

set_image_tag() {
    { grep -v '^IMAGE_TAG=' .env || true; echo "IMAGE_TAG=$1"; } > .env.tmp
    mv .env.tmp .env
}

is_running() {
    local id
    id=$(docker compose -f "$COMPOSE_FILE" ps -q api) && [[ -n "$id" ]] &&
        [[ $(docker inspect --format '{{.Config.Image}}' "$id") == "$IMAGE:$1" ]]
}

is_healthy() {
    local attempt
    for ((attempt = 1; attempt <= HEALTH_RETRIES; attempt++)); do
        curl -fsS --max-time 5 "$HEALTH_URL" 2> /dev/null |
            jq -e --arg v "$MODEL_VERSION" \
                '.status == "ok" and (.model.version | tostring) == $v' > /dev/null &&
            return 0
        sleep "$HEALTH_DELAY"
    done
    return 1
}

start() {
    set_image_tag "$1" &&
        docker compose -f "$COMPOSE_FILE" up -d --no-deps --force-recreate api &&
        is_running "$1" && is_healthy
}

# Runs on every exit. If the new image was configured but not confirmed,
# whether by a failed check, an error or a cancelled job, restore the old one.
rollback() {
    local status=$?
    trap - EXIT INT TERM
    set +e
    if ((active)); then
        log "Deployment of $TARGET failed; rolling back to $PREVIOUS"
        if start "$PREVIOUS"; then
            rm -f "$STATE_FILE"
            log "Rollback succeeded: $PREVIOUS"
        else
            log "CRITICAL: rollback failed; $STATE_FILE keeps $PREVIOUS for the next run"
        fi
    fi
    exit "$status"
}

TARGET=${1:-}
if [[ ! "$TARGET" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Usage: $0 <40-character commit SHA>" >&2
    exit 2
fi

cd "$DEPLOY_DIR"
exec 9> .deploy.lock
if ! flock -w "${LOCK_TIMEOUT:-120}" 9; then
    log "Another deployment holds the lock; giving up"
    exit 1
fi

MODEL_VERSION=$(env_value MODEL_VERSION)
MODEL_VERSION=${MODEL_VERSION:-unknown}
PREVIOUS=$(env_value IMAGE_TAG)
: "${PREVIOUS:?Set IMAGE_TAG in .env}"

# A state file means an earlier run stopped halfway: the tag it saved is the
# last image known to work, whatever .env says now.
if [[ -f "$STATE_FILE" ]]; then
    PREVIOUS=$(< "$STATE_FILE")
    log "Unfinished deployment found; last good image is $PREVIOUS"
elif [[ "$TARGET" == "$PREVIOUS" ]] && is_running "$TARGET" && is_healthy; then
    log "Image $TARGET is already running and healthy"
    exit 0
fi

active=0
trap rollback EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

log "Pulling $IMAGE:$TARGET"
docker pull "$IMAGE:$TARGET"

# cd.yml sets VERIFY_MAIN_HEAD: check again, now under the lock, that no newer
# commit reached main. Manual deployments and rollbacks skip this.
if [[ "${VERIFY_MAIN_HEAD:-false}" == true ]]; then
    head=$(git ls-remote https://github.com/SamuelCrespo22/laia_project_group_12.git \
        refs/heads/main | cut -f1)
    [[ "$head" =~ ^[0-9a-f]{40}$ ]] || { log "Could not read the head of main"; exit 1; }
    if [[ "$head" != "$TARGET" ]]; then
        log "Skipping outdated deployment: main is at $head"
        exit 0
    fi
fi

echo "$PREVIOUS" > "$STATE_FILE"
active=1
log "Starting $TARGET (model version $MODEL_VERSION)"
start "$TARGET"
active=0
rm -f "$STATE_FILE"
log "Deployment succeeded: $TARGET"
