#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
METHOD="${1:-all}"
shift || true
exec "${PYTHON:-python}" run_batch.py "$METHOD" --execute --resume "$@"
