#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
export SPLIT_SEED="${SPLIT_SEED:-42}"
python run_property_experiments.py "$@"
python evaluate_property_inference.py
