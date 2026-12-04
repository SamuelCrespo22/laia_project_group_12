#!/usr/bin/env bash
# Deploy the MLflow champion model to VM 2 when its version changes.
#
#   deploy_model.sh                 check once and deploy if needed
#   deploy_model.sh --install-cron  run that check every 5 minutes
#
# Keep this script next to compose.vm2.yml and a .env file with IMAGE_TAG and
# MLFLOW_URL. A model that fails its health check is rolled back and not retried.
set -euo pipefail
umask 077

DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT="$DEPLOY_DIR/$(basename "${BASH_SOURCE[0]}")"
COMPOSE_FILE=compose.vm2.yml
MODEL_DIR=${MODEL_DIR:-/opt/flight-delay/models}
REGISTERED_MODEL=${REGISTERED_MODEL:-flight-delay-severity}
HEALTH_URL=${HEALTH_URL:-http://localhost:8080/health}
HEALTH_RETRIES=${HEALTH_RETRIES:-30}
HEALTH_DELAY=${HEALTH_DELAY:-2}
BACKUP=.deploy-model.previous

log() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }

install_cron() {
    local line="*/5 * * * * bash $SCRIPT >> $DEPLOY_DIR/deploy_model.log 2>&1"
    { crontab -l 2>/dev/null | grep -vF "$SCRIPT" || true; echo "$line"; } | crontab -
    log "Installed: $line"
}

# The container reads MODEL_VERSION from .env through Compose. Only the API is
# recreated, so Prometheus and Grafana keep running through a deployment.
start_api() {
    {
        if [[ "$2" == bundle ]] || grep -qx 'NODRIFT_CLASSIFY=1' .env; then
            grep -Ev '^(MODEL_VERSION|NODRIFT_CLASSIFY|NODRIFT_MODEL_ROOT)=' .env || true
        else
            grep -v '^MODEL_VERSION=' .env || true
        fi
        printf 'MODEL_VERSION=%s\n' "$1"
        if [[ "$2" == bundle ]]; then
            printf 'NODRIFT_CLASSIFY=1\nNODRIFT_MODEL_ROOT=/app/models/nodrift\n'
        fi
    } > .env.tmp
    mv .env.tmp .env
    unset MODEL_VERSION NODRIFT_CLASSIFY NODRIFT_MODEL_ROOT
    docker compose -f "$COMPOSE_FILE" up -d --force-recreate api
}

smoke_bundle() {
    local request_id="nodrift-deploy-$(date +%s)-$$" payload response log_file attempt
    payload=$(jq -ce --arg id "$request_id" '.instances | select(length == 1) | {instances: ., request_id: $id, mode: "sandbox"}' "$NODRIFT_SMOKE_REQUEST") || return 1
    response=$(curl -fsS --max-time "${NODRIFT_SMOKE_TIMEOUT:-30}" -H 'Content-Type: application/json' \
        --data-binary "$payload" "${HEALTH_URL%/health}/classify") || return 1
    jq -e '.classifications | length == 1' <<< "$response" > /dev/null || return 1
    log_file="sandbox/predictions-$(date -u +%F).jsonl"
    for ((attempt = 0; attempt < HEALTH_RETRIES; attempt++)); do
        if docker compose -f "$COMPOSE_FILE" exec -T api cat "/app/logs/traffic/$log_file" 2>/dev/null |
            jq -se --arg id "$request_id" --arg v "$1" \
                'any(.[]; .request_id == $id and .model.version == $v and .fallback == 0 and (.probabilities[0] | length == 3))' >/dev/null; then
            return 0
        fi
        sleep "$HEALTH_DELAY"
    done
    return 1
}

clear_backup() {
    rm -f "$BACKUP/.env" "$BACKUP/model.joblib" "$BACKUP/current.json" "$BACKUP/active"
    rmdir "$BACKUP"
}

restore_model() {
    local version
    cp -p "$BACKUP/.env" .env.tmp && mv .env.tmp .env || return 1
    if [[ -f "$BACKUP/model.joblib" ]]; then
        cp -p "$BACKUP/model.joblib" "$MODEL_DIR/model.joblib.tmp" && mv "$MODEL_DIR/model.joblib.tmp" "$MODEL_DIR/model.joblib" || return 1
    else
        rm -f "$MODEL_DIR/model.joblib" || return 1
    fi
    if [[ -f "$BACKUP/current.json" ]]; then
        cp -p "$BACKUP/current.json" "$MODEL_DIR/nodrift/current.json.tmp" && mv "$MODEL_DIR/nodrift/current.json.tmp" "$MODEL_DIR/nodrift/current.json" || return 1
    else
        rm -f "$MODEL_DIR/nodrift/current.json" || return 1
    fi
    version=$(sed -n 's/^MODEL_VERSION=//p' .env | tail -n 1)
    unset MODEL_VERSION NODRIFT_CLASSIFY NODRIFT_MODEL_ROOT
    if [[ -f "$BACKUP/model.joblib" ]]; then
        docker compose -f "$COMPOSE_FILE" up -d --force-recreate api && is_healthy "${version:-unknown}" || return 1
    else
        docker compose -f "$COMPOSE_FILE" stop api || return 1
    fi
    clear_backup
}

is_healthy() {
    local attempt reported
    for ((attempt = 1; attempt <= HEALTH_RETRIES; attempt++)); do
        reported=$(curl -fsS "$HEALTH_URL" 2>/dev/null | jq -r .model.version || true)
        [[ "$reported" == "$1" ]] && return 0
        sleep "$HEALTH_DELAY"
    done
    return 1
}

deploy() {
    cd "$DEPLOY_DIR"
    exec 9> .deploy.lock
    flock -n 9 || exit 0
    [[ ! -f .deploy-image.previous ]] || { log "Image deployment needs recovery first"; exit 1; }
    if [[ -f "$BACKUP/active" ]]; then
        restore_model || { log "CRITICAL: interrupted model deployment could not be restored"; exit 1; }
    elif [[ -d "$BACKUP" ]]; then
        clear_backup
    fi

    # shellcheck disable=SC1091
    source .env
    : "${MLFLOW_URL:?Set MLFLOW_URL in .env}"
    : "${IMAGE_TAG:?Set IMAGE_TAG in .env}"

    local info version run_id installed failed format=joblib
    local model="$MODEL_DIR/model.joblib"
    info=$(curl -fsS -G "$MLFLOW_URL/api/2.0/mlflow/registered-models/alias" \
        --data-urlencode "name=$REGISTERED_MODEL" --data-urlencode "alias=champion")
    version=$(jq -r .model_version.version <<< "$info")
    run_id=$(jq -r .model_version.run_id <<< "$info")
    [[ "$version" =~ ^[0-9]+$ ]] || { log "Invalid champion version"; exit 1; }
    if jq -e 'any(.model_version.tags[]?; .key == "bundle_sha256")' <<< "$info" >/dev/null; then
        format=bundle
    fi
    installed=$(cat "$MODEL_DIR/VERSION" 2> /dev/null || true)
    failed=$(cat "$MODEL_DIR/FAILED_VERSION" 2> /dev/null || true)
    if [[ "$version" == "$installed" || "$version" == "$failed" ]]; then
        exit 0
    fi

    log "Deploying champion version $version (run $run_id)"
    if [[ "$format" == bundle ]]; then
        : "${NODRIFT_SMOKE_REQUEST:?Set NODRIFT_SMOKE_REQUEST to a local JSON file with one BTS flight}"
        [[ -r "$NODRIFT_SMOKE_REQUEST" && -f "$model" ]] || { log "Smoke request or legacy rollback model missing"; exit 1; }
        mkdir -p -m 755 "$MODEL_DIR/nodrift"
    else
        curl -fsS -o "$model.tmp" "$MLFLOW_URL/get-artifact?path=pipeline.joblib&run_uuid=$run_id"
        chmod 644 "$model.tmp"
    fi
    mkdir "$BACKUP"
    cp -p .env "$BACKUP/.env"
    if [[ -f "$model" ]]; then cp -p "$model" "$BACKUP/model.joblib"; fi
    if [[ -f "$MODEL_DIR/nodrift/current.json" ]]; then cp -p "$MODEL_DIR/nodrift/current.json" "$BACKUP/current.json"; fi
    touch "$BACKUP/active"

    if activate "$format" "$version" "$model" && start_api "$version" "$format" && is_healthy "$version" &&
        { [[ "$format" == joblib ]] || smoke_bundle "$version"; }; then
        clear_backup
        echo "$version" > "$MODEL_DIR/VERSION.tmp"
        mv "$MODEL_DIR/VERSION.tmp" "$MODEL_DIR/VERSION"
        rm -f "$MODEL_DIR/FAILED_VERSION"
        log "Deployed champion version $version"
        exit 0
    fi

    echo "$version" > "$MODEL_DIR/FAILED_VERSION"
    if restore_model; then
        log "Version $version failed; rolled back to version $installed"
    else
        log "Version $version failed; previous API could not be restored"
    fi
    exit 1
}

activate() {
    if [[ "$1" == bundle ]]; then
        docker compose -f "$COMPOSE_FILE" run --rm --no-deps -T --user "$(id -u):$(id -g)" \
            -v "$MODEL_DIR/nodrift:/model-sync" --entrypoint python api \
            -m scripts.sync_nodrift_bundle --tracking-uri "$MLFLOW_URL" --output /model-sync \
            --name "$REGISTERED_MODEL" --version "$2"
    else
        mv "$3.tmp" "$3"
    fi
}

case "${1:-}" in
    --install-cron) install_cron ;;
    --verify-bundle)
        cd "$DEPLOY_DIR"
        # shellcheck disable=SC1091
        source .env
        smoke_bundle "${MODEL_VERSION:?Missing active model version}"
        ;;
    "") deploy ;;
    *) echo "Usage: $0 [--install-cron|--verify-bundle]" >&2; exit 2 ;;
esac
