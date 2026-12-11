#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TEST_DIR="/home/mlops/performance-test"
TRAFFIC_DIR="/opt/flight-delay/traffic"
REPORTS_DIR="/opt/flight-delay/reports"
PERFORMANCE_FILE="${PERFORMANCE_FILE:-$PROJECT_DIR/src/monitoring/performance.py}"

if [[ ! -f "$PERFORMANCE_FILE" ]]; then
    echo "ERRO: Ficheiro de performance nao encontrado: $PERFORMANCE_FILE" >&2
    exit 1
fi

exec 9>"$TEST_DIR/sandbox.lock"

if ! flock -n 9; then
    echo "Ja existe um processamento sandbox em execucao."
    exit 0
fi

API_IMAGE=$(docker inspect -f '{{.Image}}' flight-delay-api-1)
STAGE=".sandbox-stage-$(date +%s)-$$"

echo "=== Inicio: $(date -Is) ==="
echo "Pasta temporaria: $STAGE"

# Gerar o relatorio sem alterar os ficheiros de producao.
timeout --signal=TERM --kill-after=15s 10m \
docker run --rm \
  --name performance-sandbox-incremental \
  --network none \
  --memory 1g \
  --memory-swap 1536m \
  --cpus 1 \
  --pids-limit 128 \
  --mount type=bind,source="$PERFORMANCE_FILE",target=/app/performance_incremental.py,readonly \
  --mount type=bind,source="$TRAFFIC_DIR",target=/app/logs/traffic,readonly \
  --mount type=bind,source="$REPORTS_DIR",target=/app/reports \
  --workdir /app \
  --env PYTHONPATH=/app \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint python \
  "$API_IMAGE" \
  /app/performance_incremental.py \
  --mode sandbox \
  --traffic-dir /app/logs/traffic \
  --output "/app/reports/performance/$STAGE" \
  --incremental

# Validar e publicar apenas apos sucesso.
docker run --rm \
  --network none \
  --memory 256m \
  --cpus 1 \
  --mount type=bind,source="$REPORTS_DIR",target=/app/reports \
  --env STAGE="$STAGE" \
  --entrypoint python \
  "$API_IMAGE" -c '
import json
import os
from pathlib import Path

base = Path("/app/reports/performance")
staged = base / os.environ["STAGE"] / "sandbox"
production = base / "sandbox"

json_file = staged / "performance.json"
markdown_file = staged / "performance.md"

report = json.loads(json_file.read_text(encoding="utf-8"))

assert report["mode"] == "sandbox"
assert report["overall"]["support"] > 0
assert json_file.stat().st_size > 0
assert markdown_file.stat().st_size > 0

production.mkdir(parents=True, exist_ok=True)

os.replace(json_file, production / "performance.json")
os.replace(markdown_file, production / "performance.md")

staged.rmdir()
staged.parent.rmdir()

print("Relatorio sandbox validado e publicado.")
'

echo "=== Concluido: $(date -Is) ==="
