#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_three_datasets}"
SPLIT_SEED="${SPLIT_SEED:-42}"
SEEDS="${SEEDS:-64 256 321 456 567 678 789 1024 2048 3141}"
AGG_METHODS="${AGG_METHODS:-mean median trimmed_mean}"
LEVELS="${LEVELS:-0 1 2 3}"
ROUNDS="${ROUNDS:-50}"
export DATA_DIR
mkdir -p results
python verify_shared_splits.py --data-dir "$DATA_DIR" --split-seed "$SPLIT_SEED" --out results/split_manifest.json
for agg in $AGG_METHODS; do
  for level in $LEVELS; do
    for seed in $SEEDS; do
      dir="results/${agg}/attack_${level}of9/seed_${seed}"
      if [[ -f "$dir/COMPLETE" ]]; then echo "SKIP $dir"; continue; fi
      mkdir -p "$dir"
      echo "START FedAvg agg=$agg malicious=$level seed=$seed split=$SPLIT_SEED"
      if python -u run_experiment.py --seed "$seed" --split-seed "$SPLIT_SEED" \
          --malicious "$level" --aggregator "$agg" --rounds "$ROUNDS" \
          --output results > "$dir/run.log" 2>&1; then
        echo "COMPLETE $dir"
      else
        touch "$dir/FAILED"
        echo "FAILED $dir: tail -n 60 $dir/run.log" >&2
        tail -n 30 "$dir/run.log" >&2
        exit 1
      fi
    done
  done
done
