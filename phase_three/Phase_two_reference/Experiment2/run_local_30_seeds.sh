#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python fixed_protocol.py prepare
python run_batch.py "${1:-all}" --execute --resume "${@:2}"
