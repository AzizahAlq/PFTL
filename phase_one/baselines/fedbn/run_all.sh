#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PORT="${PORT:-50112}"
SEEDS=(${SEEDS:-32 123 12 999 308 5 77 45 101 190 17 42 88 202 314 512 2468 8088 2026 4096 64 1357 321 456 567 678 9099 1024 2048 3141})
mkdir -p logs
exec 9>".batch.lock"
flock -n 9 || { echo 'Already running'; exit 1; }
for seed in "${SEEDS[@]}"; do
  echo "=== fedbn seed=$seed ==="
  SEED="$seed" PORT="$PORT" bash "$ROOT/run_one.sh"
done
python "$ROOT/collect_results.py"
