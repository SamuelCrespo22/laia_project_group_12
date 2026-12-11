#!/usr/bin/env bash
# Pin each requirements file, with hashes, into a .lock next to it.
# Existing pins are kept; pass --upgrade to move them to the newest allowed versions.
set -euo pipefail

cd "$(dirname "$0")/.."

for input in requirements.txt docker/requirements-serving.txt docker/requirements-training.txt; do
  uv pip compile "$input" \
    --output-file "${input%.txt}.lock" \
    --universal \
    --python-version 3.12 \
    --generate-hashes \
    --custom-compile-command "scripts/lock_requirements.sh" \
    --quiet \
    "$@"
done
