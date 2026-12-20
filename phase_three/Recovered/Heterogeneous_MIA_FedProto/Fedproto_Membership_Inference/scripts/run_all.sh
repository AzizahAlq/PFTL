#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/logs"
exec 9>"$ROOT/.batch.lock"
flock -n 9 || { echo "Another batch is running";exit 1; }
for seed in 64 256 321 456 567 678 789 1024 2048 3141;do
 echo "==== Seed $seed ===="
 SEED="$seed" PORT="${PORT:-50058}" bash "$ROOT/scripts/run_one.sh"
done
"${PY:-python}" "$ROOT/scripts/summarize_results.py" "$ROOT/results" "$ROOT/results/summary.csv"
