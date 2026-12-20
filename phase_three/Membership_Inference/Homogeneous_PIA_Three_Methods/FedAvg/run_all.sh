#!/usr/bin/env bash
export PATH="/nfs/aalqahtani/venv314/bin:$PATH"
export PYTHONPATH="/nfs/aalqahtani${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

set -Eeuo pipefail
cd "$(dirname "$0")"
export SPLIT_SEED="${SPLIT_SEED:-42}"
python run_property_experiments.py "$@"
python evaluate_property_inference.py
