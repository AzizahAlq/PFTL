#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS=(64 256 321 456 567 678 789 1024 2048 3141)
#32 123 12 999 308 5 77 45 101 190)
if [[ -n "${SEEDS_OVERRIDE:-}" ]]; then read -r -a SEEDS <<< "$SEEDS_OVERRIDE"; fi
for seed in "${SEEDS[@]}"; do
 for group in shadow heldout; do
  for property in 0 1; do
   echo "===== seed=$seed group=$group property=$property ====="
   SEED="$seed" RUN_GROUP="$group" PROPERTY_VALUE="$property" bash "$ROOT/scripts/run_one.sh"
  done
 done
done
"${PYTHON:-python}" "$ROOT/analysis/evaluate.py" --root "$ROOT"
