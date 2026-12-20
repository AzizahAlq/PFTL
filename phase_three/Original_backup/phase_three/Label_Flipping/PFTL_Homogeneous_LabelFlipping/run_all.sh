#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
METHOD="PFTL"
DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_three_datasets}"
SPLIT_SEED="${SPLIT_SEED:-42}"
SEEDS="${SEEDS:-64 256 321 456 567 678 789 1024 2048 3141}"
AGG_METHODS="${AGG_METHODS:-mean median trimmed_mean}"
LEVELS="${LEVELS:-0 1 2 3}"
ROUNDS="${ROUNDS:-50}"
LABEL_FLIP_RATE="${LABEL_FLIP_RATE:-1.0}"
PORT="${PORT:-50062}"
MAX_RUN_SECONDS="${MAX_RUN_SECONDS:-14400}"
mkdir -p results
for i in $(seq 1 9); do
  printf -v nn "%02d" "$i"
  test -f "$DATA_DIR/cic2017_client${nn}.csv" || { echo "Missing client $nn CSV" >&2; exit 2; }
done
if ! python verify_shared_splits.py --data-dir "$DATA_DIR" --split-seed "$SPLIT_SEED" --out results/split_manifest.json; then
  echo "Split manifest validation failed" >&2; exit 2
fi
for agg in $AGG_METHODS; do
  for level in $LEVELS; do
    for seed in $SEEDS; do
      dir="results/${agg}/attack_${level}of9/seed_${seed}"
      mkdir -p "$dir/server"
      if [[ -f "$dir/COMPLETE" ]]; then echo "SKIP $dir"; continue; fi
      rm -f "$dir/FAILED"
      echo "START $METHOD $agg malicious=$level seed=$seed split=$SPLIT_SEED"
      export SEED="$seed" SPLIT_SEED NUM_ROUNDS="$ROUNDS" AGG_METHOD="$agg" \
        LABEL_FLIP_RATE DATA_DIR
      export ATTACK_CONDITION="$([[ "$level" == 0 ]] && echo clean || echo attack_${level}of9)"
      export GATE_ENABLED=1 LABEL_ATTACK=cyclic UPDATE_ATTACK=none
      export MIA_ENABLED=0
      SERVER_ADDRESS="0.0.0.0:$PORT" OUT_DIR="$PWD/$dir/server" \
        python -u PTFL_Aggregator.py >"$dir/server.log" 2>&1 &
      server_pid=$!
      pids=()
      cleanup() {
        for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
      }
      trap cleanup EXIT INT TERM
      sleep 3
      if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Server failed: $dir" >&2
        touch "$dir/FAILED"; cleanup; trap - EXIT INT TERM; continue
      fi
      for i in $(seq 1 9); do
        printf -v nn "%02d" "$i"
        malicious=0
        if ((i <= level)); then malicious=1; fi
        CLIENT_ID="client$i" CSV_PATH="$DATA_DIR/cic2017_client${nn}.csv" \
          IS_MALICIOUS="$malicious" SERVER_ADDRESS="localhost:$PORT" \
          OUT_DIR="$PWD/$dir/client$i" \
          python -u pftl_client_CNN.py >"$dir/client${i}.log" 2>&1 &
        pids+=("$!")
      done
      failed=0
      deadline=$((SECONDS + MAX_RUN_SECONDS))
      for pid in "${pids[@]}"; do
        while kill -0 "$pid" 2>/dev/null; do
          if (( SECONDS >= deadline )); then
            echo "Timeout: $dir" >&2; failed=1; break
          fi
          sleep 5
        done
        if ((failed)); then break; fi
        wait "$pid" || failed=1
      done
      cleanup
      trap - EXIT INT TERM
      if (( ! failed )); then
        python collect_final_metrics.py "$dir" \
          --aggregator "$agg" --malicious "$level" \
          --seed "$seed" --split-seed "$SPLIT_SEED" \
          --rounds "$ROUNDS" || failed=1
      fi
      if ((failed)); then
        touch "$dir/FAILED"; echo "FAILED $dir"
      else
        rm -f "$dir/FAILED"
        touch "$dir/COMPLETE"; echo "COMPLETE $dir"
      fi
    done
  done
done
