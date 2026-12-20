#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python run_sweeps.py hyperparameters --execute --resume "$@"
