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
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

DEPLOY_DIR=${DEPLOY_DIR:-/home/mlops/flight-delay}
COMPOSE_FILE=compose.vm2.yml
IMAGE=ghcr.io/samuelcrespo22/laia_project_group_12-serving
HEALTH_URL=${HEALTH_URL:-http://localhost:8080/health}
HEALTH_RETRIES=${HEALTH_RETRIES:-30}
HEALTH_DELAY=${HEALTH_DELAY:-2}
STATE_FILE=.deploy-image.previous # last good tag while a deployment runs
CONFIG_BACKUP=.deploy-config.previous

install_config() {
    local source=$1 target=$2 mode=$3
    install -m "$mode" "$source" "$target.next" && mv -f "$target.next" "$target"
}

restore_config() {
    local file
    [[ -d "$CONFIG_BACKUP" ]] || return 0
    for file in compose.vm2.yml deploy_model.sh; do
        if [[ -f "$CONFIG_BACKUP/$file" ]]; then
            cp -p "$CONFIG_BACKUP/$file" "$file.next" && mv -f "$file.next" "$file" || return 1
        else
            rm -f "$file" || return 1
        fi
    done
}

clear_config_backup() {
    if [[ -d "$CONFIG_BACKUP" ]]; then
        rm -f "$CONFIG_BACKUP/compose.vm2.yml" "$CONFIG_BACKUP/deploy_model.sh"
        rmdir "$CONFIG_BACKUP"
    fi
}

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
env_value() { sed -n "s/^$1=//p" .env | tail -n 1; }
# Same fallback as compose.vm2.yml: an .env written before the rename keeps NODRIFT_CLASSIFY.
period_classify() { local value; value=$(env_value PERIOD_CLASSIFY); echo "${value:-$(env_value NODRIFT_CLASSIFY)}"; }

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
    export IMAGE_TAG="$1"
    set_image_tag "$1" &&
        docker compose -f "$COMPOSE_FILE" up -d --no-deps --force-recreate api &&
        is_running "$1" && is_healthy &&
        { [[ "$(period_classify)" != 1 ]] || bash deploy_model.sh --verify-bundle; }
}

# Every deployment leaves its image on VM 2 and filled the disk. Keep the
# running image and the one before it, for a manual rollback; GHCR keeps all.
prune_images() {
    local tag
    docker image ls --format '{{.Tag}}' "$IMAGE" | while read -r tag; do
        [[ "$tag" =~ ^[0-9a-f]{40}$ && "$tag" != "$1" && "$tag" != "$2" ]] || continue
        if docker image rm "$IMAGE:$tag" > /dev/null < /dev/null; then
            log "Removed old image $tag"
        else
            log "Could not remove old image $tag"
        fi
    done
}

# Runs on every exit. If the new image was configured but not confirmed,
# whether by a failed check, an error or a cancelled job, restore the old one.
rollback() {
    local status=$?
    trap - EXIT INT TERM
    set +e
    if ((active)); then
        log "Deployment of $TARGET failed; rolling back to $PREVIOUS"
        if restore_config && start "$PREVIOUS"; then
            rm -f "$STATE_FILE"
            clear_config_backup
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
[[ ! -f .deploy-model.previous/active ]] || { log "Model deployment needs recovery first"; exit 1; }

MODEL_VERSION=$(env_value MODEL_VERSION)
MODEL_VERSION=${MODEL_VERSION:-unknown}
PREVIOUS=$(env_value IMAGE_TAG)
: "${PREVIOUS:?Set IMAGE_TAG in .env}"

# A state file means an earlier run stopped halfway: the tag it saved is the
# last image known to work, whatever .env says now.
if [[ -f "$STATE_FILE" ]]; then
    PREVIOUS=$(< "$STATE_FILE")
    log "Unfinished deployment found; last good image is $PREVIOUS"
elif [[ "${INSTALL_DEPLOY_CONFIG:-0}" != 1 ]] && [[ "$TARGET" == "$PREVIOUS" ]] && is_running "$TARGET" && is_healthy; then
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

if [[ ! -f "$STATE_FILE" ]]; then
    clear_config_backup
    if [[ "${INSTALL_DEPLOY_CONFIG:-0}" == 1 ]]; then
        mkdir "$CONFIG_BACKUP"
        for file in compose.vm2.yml deploy_model.sh; do
            if [[ -f "$file" ]]; then cp -p "$file" "$CONFIG_BACKUP/$file"; fi
        done
    fi
    echo "$PREVIOUS" > "$STATE_FILE"
fi
active=1
if [[ "${INSTALL_DEPLOY_CONFIG:-0}" == 1 ]]; then
    bash -n "$REPO/scripts/deploy_model.sh"
    install_config "$REPO/docker/compose.vm2.yml" "$COMPOSE_FILE" 644
    install_config "$REPO/scripts/deploy_model.sh" deploy_model.sh 755
    IMAGE_TAG="$TARGET" docker compose -f "$COMPOSE_FILE" config --quiet
fi
log "Starting $TARGET (model version $MODEL_VERSION)"
start "$TARGET"
active=0
rm -f "$STATE_FILE"
clear_config_backup
log "Deployment succeeded: $TARGET"
prune_images "$TARGET" "$PREVIOUS" || log "Could not list old images"
