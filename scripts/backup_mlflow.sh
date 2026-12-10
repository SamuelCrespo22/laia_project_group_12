#!/usr/bin/env bash
# Nightly backup of the MLflow database and artifacts on VM 1; keeps the last 7.
#
#   backup_mlflow.sh                 back up once
#   backup_mlflow.sh --install-cron  back up every day at 03:00 VM 1 time (WET/WEST)
#
# Keep this script next to compose.vm1.yml, with the mlflow service running.
# Each backup is BACKUP_DIR/mlflow-<UTC time>.tar.gz with mlflow-backup.db and
# artifacts/. Restore procedure: docs/docker_packaging.md.
set -Eeuo pipefail

DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPT="$DEPLOY_DIR/$(basename "${BASH_SOURCE[0]}")"
COMPOSE_FILE=compose.vm1.yml
BACKUP_DIR=${BACKUP_DIR:-/opt/mlflow-backups}
KEEP=${KEEP:-7}

log() { echo "$(date -u +%FT%TZ) $*"; }
fail() {
    log "backup FAILED: $*"
    exit 1
}
step=start
trap 'fail "$step (line $LINENO)"' ERR

install_cron() {
    local line="0 3 * * * bash $SCRIPT >> $DEPLOY_DIR/backup_mlflow.log 2>&1"
    { crontab -l 2>/dev/null | grep -vF "$SCRIPT" || true; echo "$line"; } | crontab -
    log "Installed: $line"
}

# Copied with SQLite's backup API, which is consistent while MLflow writes,
# and checked before it is archived.
SNAPSHOT='
import sqlite3, sys
source, target = sqlite3.connect(sys.argv[1]), sqlite3.connect(sys.argv[2])
source.backup(target)
result = target.execute("PRAGMA integrity_check").fetchone()[0]
target.close()
source.close()
if result != "ok":
    sys.exit("integrity_check: " + result)
'

# Runs as root in the container: $1 is the MLflow volume, $2 the backup folder,
# $3 the archive name. The archive only gets its final name once it has been
# written and read back, so an interrupted run never leaves a backup that looks
# valid; partial files of earlier runs are removed.
ARCHIVE='
set -e
partial="$2/.$3.partial"
rm -f "$2"/.mlflow-*.tar.gz.partial
if tar czf "$partial" -C "$1" mlflow-backup.db artifacts &&
    listing=$(tar tzf "$partial") &&
    printf "%s\n" "$listing" | grep -qx mlflow-backup.db; then
    mv "$partial" "$2/$3"
else
    rm -f "$partial"
    exit 1
fi
'

if [[ "${1:-}" == --install-cron ]]; then
    install_cron
    exit 0
fi

[[ "$KEEP" =~ ^[1-9][0-9]*$ ]] || fail "KEEP must be a positive integer, got '$KEEP'"
cd "$DEPLOY_DIR"

step="finding the mlflow container"
container=$(docker compose -f "$COMPOSE_FILE" ps -q mlflow)
[[ -n "$container" ]] || fail "the mlflow service is not running"

step="database snapshot"
docker compose -f "$COMPOSE_FILE" exec -T mlflow python -c "$SNAPSHOT" \
    /mlflow/mlflow.db /mlflow/mlflow-backup.db

step=archive
name="mlflow-$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
docker run --rm --volumes-from "$container:ro" -v "$BACKUP_DIR":/backup alpine:3.20 \
    sh -c "$ARCHIVE" sh /mlflow /backup "$name"
[[ -s "$BACKUP_DIR/$name" ]] || fail "$name is missing from $BACKUP_DIR"

step=retention
# Names sort by time; other files in the folder are never touched. The
# archives belong to root, so -f keeps rm from asking when run from a terminal.
shopt -s nullglob
backups=("$BACKUP_DIR"/mlflow-*.tar.gz)
excess=$((${#backups[@]} - KEEP))
if ((excess > 0)); then
    rm -f -- "${backups[@]:0:excess}"
fi

log "backup ok: $name ($(du -h "$BACKUP_DIR/$name" | cut -f1))"
