#!/usr/bin/env bash
set -u
set -o pipefail
cd "$(dirname "$0")" || exit 1
PYTHON="${PYTHON:-python3.10}"
SEEDS=(32 123 12 999 308 5 77 45 101 190 17 42 88 202 314 512 777 888 2026 4096 7 21 55 66 111 256 333 444 1024 2048)
NUM_CLIENTS=6
PORT="${PORT:-50051}"
mkdir -p batch_logs_fedper logs/fedper_share_all_except_clf
CLIENT_PIDS=()
SERVER_PID=""
cleanup() {
  if [[ ${#CLIENT_PIDS[@]} -gt 0 ]]; then
    for pid in "${CLIENT_PIDS[@]}"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
    done
  fi
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM
[[ -f aggregator_fedper.py ]] || { echo "ERROR: Missing aggregator_fedper.py"; exit 1; }
for C in 1 2 3 4 5 6; do [[ -f "client${C}_fedper.py" ]] || { echo "ERROR: Missing client${C}_fedper.py"; exit 1; }; done
echo "============================================================"
echo " FEDPER 30-SEED BATCH"
echo "============================================================"
echo "Python: $PYTHON | Clients: $NUM_CLIENTS | Port: $PORT | Seeds: ${#SEEDS[@]}"
IDXSEED=0
for S in "${SEEDS[@]}"; do
  IDXSEED=$((IDXSEED+1))
  echo; echo "============================================================"; echo " FEDPER SEED $S | $IDXSEED/${#SEEDS[@]}"; echo "============================================================"
  export SEED="$S" NUM_CLIENTS="$NUM_CLIENTS" PORT="$PORT"
  SLOG="batch_logs_fedper/server_seed_${S}.log"
  "$PYTHON" aggregator_fedper.py >"$SLOG" 2>&1 & SERVER_PID=$!
  echo "Aggregator PID: $SERVER_PID"; echo "Waiting for aggregator on port $PORT..."
  READY=0; A=1
  while [[ $A -le 30 ]]; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "ERROR: Aggregator exited."; cat "$SLOG"; exit 1; fi
    if command -v nc >/dev/null 2>&1; then
      if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then READY=1; break; fi
    else sleep 3; READY=1; break
    fi
    sleep 1; A=$((A+1))
  done
  [[ $READY -eq 1 ]] || { echo "ERROR: Aggregator not ready."; cat "$SLOG"; exit 1; }
  echo "Aggregator ready."; CLIENT_PIDS=()
  for C in 1 2 3 4 5 6; do
    "$PYTHON" "client${C}_fedper.py" >"batch_logs_fedper/client${C}_seed_${S}.log" 2>&1 &
    CPID=$!; CLIENT_PIDS+=("$CPID"); echo "Started client${C} PID=${CPID}"
  done
  FAILED=0; I=0
  while [[ $I -lt ${#CLIENT_PIDS[@]} ]]; do
    C=$((I+1)); CPID="${CLIENT_PIDS[$I]}"
    if wait "$CPID"; then echo "client${C} completed for seed $S."; else echo "ERROR: client${C} failed for seed $S."; FAILED=1; fi
    I=$((I+1))
  done
  if kill -0 "$SERVER_PID" 2>/dev/null; then kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true; fi
  SERVER_PID=""; CLIENT_PIDS=()
  [[ $FAILED -eq 0 ]] || { echo "Stopping: seed $S failed."; exit 1; }
  echo "Current CSV status:"
  for C in 1 2 3 4 5 6; do
    F="logs/fedper_share_all_except_clf/client${C}_FedPer_30seeds_final.csv"
    if [[ -f "$F" ]]; then N=$(awk 'END {print NR-1}' "$F"); echo "  client${C}: ${N}/30 rows"; else echo "  client${C}: final CSV not found"; fi
  done
done
echo "============================================================"; echo " ALL 30 FEDPER SEEDS COMPLETED"; echo "============================================================"
