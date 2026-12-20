#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PORT="${PORT:-50054}" SPLIT_SEED="${SPLIT_SEED:-42}" python run_property_experiments.py "$@"
python evaluate_property_inference.py
