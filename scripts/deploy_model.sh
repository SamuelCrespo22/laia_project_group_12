#!/usr/bin/env bash
# Deploy the MLflow champion model to VM 2 when its version changes.
#
#   deploy_model.sh                 check once and deploy if needed
#   deploy_model.sh --after-image <SHA>  run that check after cd.yml deployed an image
#   deploy_model.sh --install-cron  old cron alternative; deploy-model.yml now runs the check hourly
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
        if [[ "$2" == bundle ]] || grep -qx 'PERIOD_CLASSIFY=1' .env; then
            grep -Ev '^(MODEL_VERSION|PERIOD_CLASSIFY|PERIOD_MODEL_ROOT)=' .env || true
        else
            grep -v '^MODEL_VERSION=' .env || true
        fi
        printf 'MODEL_VERSION=%s\n' "$1"
        if [[ "$2" == bundle ]]; then
            printf 'PERIOD_CLASSIFY=1\nPERIOD_MODEL_ROOT=/app/models/bundles\n'
        elif grep -Eq '^(PERIOD_CLASSIFY|NODRIFT_CLASSIFY)=1$' .env; then
            printf 'PERIOD_CLASSIFY=0\n'
        fi
    } > .env.tmp
    mv .env.tmp .env
    unset MODEL_VERSION PERIOD_CLASSIFY PERIOD_MODEL_ROOT
    docker compose -f "$COMPOSE_FILE" up -d --force-recreate api
}

# Compatibility with shell environments from the previous deployment.
MODEL_SMOKE_REQUEST=${MODEL_SMOKE_REQUEST:-${NODRIFT_SMOKE_REQUEST:-}}
MODEL_SMOKE_TIMEOUT=${MODEL_SMOKE_TIMEOUT:-${NODRIFT_SMOKE_TIMEOUT:-30}}

# A continuous-training version serves flights only from its held-out start,
# so its registration stores one held-out flight as the smoke_request tag.
# That tag comes first; versions without it keep MODEL_SMOKE_REQUEST or the
# published default below.
smoke_tag() {
    jq -r '[.model_version.tags[]? | select(.key == "smoke_request") | .value][0] // empty'
}

smoke_request() {
    if [[ -n ${MODEL_SMOKE_TAG:-} ]]; then
        printf '%s\n' "$MODEL_SMOKE_TAG"
    elif [[ -n ${MODEL_SMOKE_REQUEST:-} ]]; then
        cat "$MODEL_SMOKE_REQUEST"
    else
        # Unique published BTS flight, also usable on a fresh VM.
        echo '{"instances":[{"FL_DATE":"2023-07-31","OP_UNIQUE_CARRIER":"AA","OP_CARRIER_FL_NUM":"1","ORIGIN":"JFK","DEST":"LAX","CRS_DEP_TIME":600,"CRS_ARR_TIME":859,"CRS_ELAPSED_TIME":359,"DISTANCE":2475}]}'
    fi
}

smoke_bundle() {
    local request_id="model-deploy-$(date +%s)-$$" payload response log_file attempt
    payload=$(smoke_request | jq -ce --arg id "$request_id" '.instances | select(length == 1) | {instances: ., request_id: $id, mode: "sandbox"}') || return 1
    response=$(curl -fsS --max-time "${MODEL_SMOKE_TIMEOUT:-30}" -H 'Content-Type: application/json' \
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
        cp -p "$BACKUP/current.json" "$MODEL_DIR/bundles/current.json.tmp" && mv "$MODEL_DIR/bundles/current.json.tmp" "$MODEL_DIR/bundles/current.json" || return 1
    else
        rm -f "$MODEL_DIR/bundles/current.json" || return 1
    fi
    version=$(sed -n 's/^MODEL_VERSION=//p' .env | tail -n 1)
    unset MODEL_VERSION PERIOD_CLASSIFY PERIOD_MODEL_ROOT
    if [[ -f "$BACKUP/model.joblib" ]]; then
        docker compose -f "$COMPOSE_FILE" up -d --force-recreate api && is_healthy "${version:-unknown}" || return 1
    else
        docker compose -f "$COMPOSE_FILE" stop api || return 1
    fi
    clear_backup
}

# Lineage: the registered version records the serving image now running it.
# A failure here is logged; it does not undo a healthy deployment.
record_deployment() {
    local body
    body=$(jq -cn --arg name "$REGISTERED_MODEL" --arg version "$1" \
        --arg value "image=$IMAGE_TAG deployed_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
        '{name: $name, version: $version, key: "deployment.vm2", value: $value}')
    curl -fsS -X POST -H 'Content-Type: application/json' --data "$body" \
        "$MLFLOW_URL/api/2.0/mlflow/model-versions/set-tag" > /dev/null ||
        log "Could not record the deployment on version $1"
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
    if [[ -n ${1:-} ]]; then
        flock -w 120 9
    else
        flock -n 9 || exit 0
    fi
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
    if [[ -n ${1:-} && "$1" != "$IMAGE_TAG" ]]; then
        log "Skipping superseded image $1"
        return
    fi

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
    MODEL_SMOKE_TAG=$(smoke_tag <<< "$info")
    installed=$(cat "$MODEL_DIR/VERSION" 2> /dev/null || true)
    failed=$(cat "$MODEL_DIR/FAILED_VERSION" 2> /dev/null || true)
    if [[ "$version" == "$installed" ]] || { [[ "$version" == "$failed" ]] && [[ "$format" != bundle || -z ${1:-} ]]; }; then
        exit 0
    fi

    log "Deploying champion version $version (run $run_id)"
    if [[ "$format" == bundle ]]; then
        local smoke_day
        smoke_day=$(smoke_request | jq -er '.instances | select(length == 1) | .[0].FL_DATE | strings')
        [[ -f "$model" ]] || { log "Legacy rollback model missing"; exit 1; }
        mkdir -p -m 755 "$MODEL_DIR/bundles"
        # Docker creates a missing bind mount as root. Change only the BTS directory.
        docker compose -f "$COMPOSE_FILE" run --rm --no-deps -T --user 0:0 --entrypoint chown api 10001:10001 /app/bts
    else
        curl -fsS -o "$model.tmp" "$MLFLOW_URL/get-artifact?path=pipeline.joblib&run_uuid=$run_id"
        chmod 644 "$model.tmp"
    fi
    mkdir "$BACKUP"
    cp -p .env "$BACKUP/.env"
    if [[ -f "$model" ]]; then cp -p "$model" "$BACKUP/model.joblib"; fi
    if [[ -f "$MODEL_DIR/bundles/current.json" ]]; then cp -p "$MODEL_DIR/bundles/current.json" "$BACKUP/current.json"; fi
    touch "$BACKUP/active"

    if activate "$format" "$version" "$model" && start_api "$version" "$format" && is_healthy "$version" &&
        { [[ "$format" == joblib ]] || smoke_bundle "$version"; }; then
        clear_backup
        echo "$version" > "$MODEL_DIR/VERSION.tmp"
        mv "$MODEL_DIR/VERSION.tmp" "$MODEL_DIR/VERSION"
        rm -f "$MODEL_DIR/FAILED_VERSION"
        log "Deployed champion version $version"
        record_deployment "$version"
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
            -v "$MODEL_DIR/bundles:/model-sync" --entrypoint python api \
            -m scripts.sync_model_bundle --tracking-uri "$MLFLOW_URL" --output /model-sync \
            --name "$REGISTERED_MODEL" --version "$2" || return 1
        # Populate the persistent daily cache as the serving user before switching traffic.
        docker compose -f "$COMPOSE_FILE" run --rm --no-deps -T --entrypoint python api \
            -c 'from pathlib import Path; import sys, pandas as pd; from src.api.period import PeriodPredictor; PeriodPredictor(Path("/app/models/bundles"), Path("/app/bts"), Path("/app/cache/features"), 0).daily(pd.Timestamp(sys.argv[1]))' "$smoke_day"
    else
        mv "$3.tmp" "$3"
    fi
}

case "${1:-}" in
    --install-cron) install_cron ;;
    --after-image) deploy "${2:?Missing deployed image SHA}" ;;
    --verify-bundle)
        cd "$DEPLOY_DIR"
        # shellcheck disable=SC1091
        source .env
        MODEL_SMOKE_TAG=$(curl -fsS -G "${MLFLOW_URL:?Set MLFLOW_URL in .env}/api/2.0/mlflow/model-versions/get" \
            --data-urlencode "name=$REGISTERED_MODEL" \
            --data-urlencode "version=${MODEL_VERSION:?Missing active model version}" | smoke_tag) || MODEL_SMOKE_TAG=
        smoke_bundle "$MODEL_VERSION"
        ;;
    "") deploy ;;
    *) echo "Usage: $0 [--after-image <SHA>|--install-cron|--verify-bundle]" >&2; exit 2 ;;
esac
