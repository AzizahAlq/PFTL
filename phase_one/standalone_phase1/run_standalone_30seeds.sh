#!/usr/bin/env bash
set -euo pipefail
BASE="/nfs/aalqahtani/PFTL/phase_one/baselines/standalone_phase1"
cd "$BASE"
export SPLIT_SEED="${SPLIT_SEED:-42}"
export RESULTS_DIR="${RESULTS_DIR:-$BASE/results_cleaned_70_15_15_split42}"
mkdir -p "$RESULTS_DIR"
exec "$(command -v python)" -u "$BASE/run_all_standalone_30_seeds.py"
