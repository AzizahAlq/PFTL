#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
BASE="$(pwd)"
PYTHON="${PYTHON:-python3}"
DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_two_datasets/ton_iot_10_virtual_clients}"
RESULTS_DIR="${RESULTS_DIR:-$BASE/results}"
#SEEDS_STR="${SEEDS:-64 256 321 456 567 678 789 1024 2048 3141}"
SEEDS_STR="${SEEDS:- 678}"
read -r -a SEED_LIST <<< "$SEEDS_STR"
ROUNDS="${ROUNDS:-50}"
FLIP_RATE="${FLIP_RATE:-1.0}"
PORT="${PORT:-50056}"
MAX_RUN_SECONDS="${MAX_RUN_SECONDS:-14400}"
SERVER_START_SECONDS="${SERVER_START_SECONDS:-5}"
RETRY_FAILED="${RETRY_FAILED:-0}"
mkdir -p "$RESULTS_DIR"
CLIENT_SCRIPTS=(fedproto_client1_MLP.py fedproto_client2_CNN.py fedproto_client3_LSTM.py fedproto_client4_Transformer.py fedproto_client5_MLP.py fedproto_client6_CNN.py fedproto_client7_LSTM.py fedproto_client8_Transformer.py fedproto_client9_MLP.py)
for f in fedproto_Aggregator.py "${CLIENT_SCRIPTS[@]}" myproto_pb2.py myproto_pb2_grpc.py; do
  [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 2; }
done
for i in {1..9}; do
  printf -v nn '%02d' "$i"
  [[ -f "$DATA_DIR/ton_iot_client${nn}.csv" ]] || { echo "Missing dataset $DATA_DIR/ton_iot_client${nn}.csv" >&2; exit 2; }
done
"$PYTHON" -c "import grpc,numpy,pandas,tensorflow,sklearn,matplotlib" || { echo "Missing Python dependencies" >&2; exit 2; }
if ! "$PYTHON" - "$FLIP_RATE" <<'PY'
import sys
v=float(sys.argv[1]); assert 0<=v<=1
PY
then echo "FLIP_RATE must be between 0 and 1" >&2; exit 2; fi
active_pids=()
cleanup() {
  for pid in "${active_pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  sleep 2
  for pid in "${active_pids[@]}"; do kill -9 "$pid" 2>/dev/null || true; done
  for pid in "${active_pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  active_pids=()
}
trap 'cleanup' EXIT
trap 'echo "Interrupted" >&2; exit 130' INT TERM
run_one() {
  local seed="$1" level="$2" run_dir="$3" pid rc failed=0 deadline now
  mkdir -p "$run_dir/server"
  for i in {1..9}; do mkdir -p "$run_dir/client$i"; done
  printf '{"seed":%s,"attack_level":%s,"flip_rate":%s,"rounds":%s,"data_dir":"%s","status":"started"}\n' \
    "$seed" "$level" "$FLIP_RATE" "$ROUNDS" "$DATA_DIR" > "$run_dir/run_manifest.json"
  rm -f "$run_dir/COMPLETE" "$run_dir/FAILED"
  echo "START seed=$seed malicious=$level/9 at $(date -Is)"
  SEED="$seed" OUT_DIR="$run_dir/server" SERVER_ADDRESS="0.0.0.0:$PORT" \
    "$PYTHON" -u fedproto_Aggregator.py > "$run_dir/server/server.log" 2>&1 &
  active_pids+=("$!")
  sleep "$SERVER_START_SECONDS"
  if ! kill -0 "${active_pids[0]}" 2>/dev/null; then echo "Server exited before clients" >&2; failed=1; fi
  if (( failed == 0 )); then
    for i in {1..9}; do
      local malicious=0
      (( i <= level )) && malicious=1
      printf -v nn '%02d' "$i"
      SEED="$seed" CLIENT_ID="client$i" IS_MALICIOUS="$malicious" LABEL_FLIP_RATE="$FLIP_RATE" \
        CSV_PATH="$DATA_DIR/ton_iot_client${nn}.csv" NUM_ROUNDS="$ROUNDS" \
        SERVER_ADDRESS="localhost:$PORT" OUT_DIR="$run_dir/client$i" \
        "$PYTHON" -u "${CLIENT_SCRIPTS[$((i-1))]}" > "$run_dir/client$i/client.log" 2>&1 &
      active_pids+=("$!")
    done
    deadline=$(( $(date +%s) + MAX_RUN_SECONDS ))
    # Avoid waiting forever on a stuck client; fail the entire federation.
    while :; do
      local running=0
      for ((i=1;i<${#active_pids[@]};i++)); do
        if kill -0 "${active_pids[$i]}" 2>/dev/null; then
          # Linux zombies can still answer kill -0, but wait below is reached once all exit.
          local st
          st="$(ps -o stat= -p "${active_pids[$i]}" 2>/dev/null || true)"
          [[ "$st" == Z* || -z "$st" ]] || running=1
        fi
      done
      (( running == 0 )) && break
      now=$(date +%s)
      if (( now >= deadline )); then echo "TIMEOUT seed=$seed level=$level" >&2; failed=1; break; fi
      if ! kill -0 "${active_pids[0]}" 2>/dev/null; then echo "Server stopped early" >&2; failed=1; break; fi
      sleep 10
    done
    if (( failed == 0 )); then
      for ((i=1;i<${#active_pids[@]};i++)); do
        rc=0; wait "${active_pids[$i]}" || rc=$?
        (( rc == 0 )) || { echo "Client $i exited $rc" >&2; failed=1; }
      done
    fi
  fi
  cleanup
  if (( failed == 0 )) && "$PYTHON" validate_results.py --results-dir "$run_dir" --seed "$seed" --attack-level "$level" --rounds "$ROUNDS" --quiet; then
    touch "$run_dir/COMPLETE"
    echo "PASS seed=$seed level=$level"
  else
    touch "$run_dir/FAILED"
    echo "FAIL seed=$seed level=$level: inspect client/server logs" >&2
    return 1
  fi
}
overall=0
for level in 0 1 2 3; do
  for seed in "${SEED_LIST[@]}"; do
    run_dir="$RESULTS_DIR/malicious_${level}/seed_${seed}"
    if [[ -f "$run_dir/COMPLETE" ]]; then echo "SKIP completed $run_dir"; continue; fi
    if [[ -d "$run_dir" && "$RETRY_FAILED" != "1" ]]; then
      echo "SKIP existing incomplete run $run_dir (set RETRY_FAILED=1 to rerun)" >&2
      overall=1
      continue
    fi
    if [[ -d "$run_dir" ]]; then
      mv "$run_dir" "${run_dir}.backup.$(date +%Y%m%d_%H%M%S)"
    fi
    run_one "$seed" "$level" "$run_dir" || overall=1
  done
done
"$PYTHON" validate_results.py --results-dir "$RESULTS_DIR" --summary || overall=1
exit "$overall"
