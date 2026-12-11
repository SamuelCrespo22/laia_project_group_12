#!/usr/bin/env bash
# Collect read-only evidence that a VM works, as one Markdown file for the report.
#
#   collect_evidence.sh            write evidence-<UTC time>-<host>.md here
#   collect_evidence.sh --smoke    also run smoke_test.py, if it is next to this script
#
# Keep it next to compose.vm1.yml or compose.vm2.yml; the compose file says which
# VM this is. Only reads: no container, file or cron entry is changed. Of .env it
# prints IMAGE_TAG, MODEL_VERSION and PERIOD_CLASSIFY (or the older NODRIFT_CLASSIFY),
# never other values.
set -uo pipefail
umask 077

DEPLOY_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
API_URL=${API_URL:-http://localhost:8080}
PROMETHEUS_URL=${PROMETHEUS_URL:-http://localhost:9090}
ALERTMANAGER_URL=${ALERTMANAGER_URL:-http://localhost:9093}
MLFLOW_LOCAL_URL=${MLFLOW_LOCAL_URL:-http://localhost:5000}
REGISTERED_MODEL=${REGISTERED_MODEL:-flight-delay-severity}
REPORTS_DIR=${REPORTS_DIR:-/opt/flight-delay/reports}
BACKUP_DIR=${BACKUP_DIR:-/opt/mlflow-backups}

smoke=false
case "${1:-}" in
    --smoke) smoke=true ;;
    "") ;;
    *) echo "Usage: $0 [--smoke]" >&2; exit 2 ;;
esac

cd "$DEPLOY_DIR" || exit 1
if [[ -f compose.vm2.yml ]]; then
    vm=vm2
elif [[ -f compose.vm1.yml ]]; then
    vm=vm1
else
    echo "No compose.vm1.yml or compose.vm2.yml in $DEPLOY_DIR" >&2
    exit 1
fi
compose="docker compose -f compose.$vm.yml"
output="$PWD/evidence-$(date -u +%Y%m%dT%H%M%SZ)-$(hostname -s).md"

section() { printf '\n## %s\n\n' "$1"; }

# Shows the command and its output, and the exit status when it fails.
run() {
    printf '```console\n$ %s\n' "$1"
    bash -o pipefail -c "$1" 2>&1 || printf '(exit status %s)\n' "$?"
    printf '```\n'
}

# A report written in Markdown, with its headings moved below this file's.
include() {
    if [[ -r "$1" ]]; then
        printf '_%s, modified %s_\n\n' "$1" "$(date -u -r "$1" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo unknown)"
        sed 's/^#/###/' "$1"
    else
        printf '_%s is missing._\n' "$1"
    fi
}

collect_vm2() {
    section "Deployed image and model"
    run "grep -E '^(IMAGE_TAG|MODEL_VERSION|PERIOD_CLASSIFY|NODRIFT_CLASSIFY)=' .env"
    run "curl -fsS $API_URL/health"
    section "Containers"
    run "$compose ps --format 'table {{.Service}}\t{{.Image}}\t{{.Status}}'"
    section "Prometheus targets"
    run "curl -fsS $PROMETHEUS_URL/api/v1/targets | jq -r '.data.activeTargets[] | \"\(.labels.job) \(.health) last scrape \(.lastScrape)\"'"
    section "Active alerts"
    run "curl -fsS $ALERTMANAGER_URL/api/v2/alerts | jq -r 'if length == 0 then \"none\" else .[] | \"\(.labels.alertname) \(.labels.severity) \(.status.state) since \(.startsAt)\" end'"
    section "Model deployments"
    run "grep -E 'Deploy|failed|rolled back|recovery' deploy_model.log | tail -n 15"
    for mode in live sandbox; do
        section "Performance report ($mode)"
        include "$REPORTS_DIR/performance/$mode/performance.md"
    done
    section "Drift report (live)"
    include "$REPORTS_DIR/drift/live/drift.md"
    if $smoke; then
        section "Smoke test"
        if [[ -f smoke_test.py ]]; then
            run "python3 smoke_test.py $API_URL"
        else
            printf '_smoke_test.py is not next to this script._\n'
        fi
    fi
}

collect_vm1() {
    section "Containers"
    run "$compose ps --format 'table {{.Service}}\t{{.Image}}\t{{.Status}}'"
    run "curl -fsS $MLFLOW_LOCAL_URL/health"
    section "Champion model"
    run "curl -fsS -G $MLFLOW_LOCAL_URL/api/2.0/mlflow/registered-models/alias --data-urlencode name=$REGISTERED_MODEL --data-urlencode alias=champion | jq '.model_version | {version, run_id, creation_timestamp, tags}'"
    section "Backups"
    run "tail -n 7 backup_mlflow.log"
    run "ls -lh $BACKUP_DIR"
}

{
    printf '# Evidence from %s (%s)\n\n' "$(hostname -s)" "$vm"
    printf 'Collected %s by `scripts/collect_evidence.sh`.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    "collect_$vm"
    section "Scheduled jobs"
    run "crontab -l"
    section "GitHub Actions runner"
    run "systemctl list-units 'actions.runner.*' --no-legend --plain"
    section "Disk"
    run "df -h /"
    run "docker system df"
} > "$output"

echo "$output"
