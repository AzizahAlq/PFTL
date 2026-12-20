#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEEDS=(64)
mkdir -p "$ROOT/logs" "$ROOT/analysis"
exec 9>"$ROOT/.batch.lock"
flock -n 9 || { echo "Batch already running"; exit 1; }
for seed in "${SEEDS[@]}"; do
    SEED="$seed" PORT="${PORT:-50057}" bash "$ROOT/scripts/run_one.sh"       2>&1 | tee "$ROOT/logs/seed_${seed}_launcher.log"
done
if [[ -f "$ROOT/scripts/summarize_results.py" ]]; then
    "${PY:-python}" "$ROOT/scripts/summarize_results.py" --results "$ROOT/results" --analysis "$ROOT/analysis"
else
    echo "NOTE: Existing summarize_results.py not included in this patch; keep your original."
fi
