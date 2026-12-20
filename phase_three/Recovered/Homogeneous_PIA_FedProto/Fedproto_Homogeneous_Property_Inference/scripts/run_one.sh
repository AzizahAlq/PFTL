#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
SEED="${SEED:?SEED required}"
RUN_GROUP="${RUN_GROUP:?RUN_GROUP required}"
PROPERTY_VALUE="${PROPERTY_VALUE:?PROPERTY_VALUE required}"
NUM_ROUNDS="${NUM_ROUNDS:-50}"
PORT="${PORT:-50054}"
TARGET_CLIENT="${TARGET_CLIENT:-1}"
TARGET_LABEL="${TARGET_LABEL:-2}"
SPLIT_SEED="${SPLIT_SEED:-42}"
SAMPLE_SIZE="${SAMPLE_SIZE:-2000}"
AGGREGATOR="${AGGREGATOR:-mean}"
[[ "$RUN_GROUP" == shadow || "$RUN_GROUP" == heldout ]]
[[ "$PROPERTY_VALUE" == 0 || "$PROPERTY_VALUE" == 1 ]]
case "$AGGREGATOR" in mean|median|trimmed_mean) ;; *) echo "Invalid aggregator"; exit 2;; esac
if [[ "$PROPERTY_VALUE" == 0 ]]; then prev=05; else prev=15; fi
if [[ "$TARGET_LABEL" == 2 ]]; then
 RUN="$ROOT/property_runs/client${TARGET_CLIENT}/${RUN_GROUP}/prevalence_${prev}pct/seed_${SEED}"
else
 RUN="$ROOT/property_runs/client${TARGET_CLIENT}/label_${TARGET_LABEL}/${RUN_GROUP}/prevalence_${prev}pct/seed_${SEED}"
fi
if [[ -f "$RUN/PASS" ]]; then echo "SKIP $RUN";exit 0;fi
if [[ -e "$RUN" ]]; then echo "Existing incomplete run; inspect/backup before rerun: $RUN" >&2;exit 2;fi
mkdir -p "$RUN/server/observed_client_prototypes" "$RUN/process_logs"
for i in {1..9};do
  printf -v suffix "%02d" "$i"
  test -s "${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_three_datasets}/cic2017_client${suffix}.csv" || {
    echo "Missing dataset client${suffix}" >&2;exit 1;}
  mkdir -p "$RUN/clients/client$i"
done
"$PYTHON" -m py_compile "$ROOT"/fedproto_client{1..9}_CNN.py "$ROOT"/fedproto_client_CNN.py "$ROOT"/fedproto_grpc_server.py
pids=()
server_pid=""
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done
  [[ -z "$server_pid" ]] || kill "$server_pid" 2>/dev/null || :
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || :; done
  [[ -z "$server_pid" ]] || wait "$server_pid" 2>/dev/null || :
}
trap cleanup EXIT
"$PYTHON" -u "$ROOT/fedproto_grpc_server.py" --port "$PORT" \
 --output "$RUN/server/observed_client_prototypes" > "$RUN/process_logs/server.log" 2>&1 &
server_pid=$!
ready=0
for ((t=0;t<90;t++));do
  if ! kill -0 "$server_pid" 2>/dev/null;then tail -40 "$RUN/process_logs/server.log";exit 1;fi
  if PORT="$PORT" "$PYTHON" - <<'PYREADY'
import socket,os
try:
 with socket.create_connection(('127.0.0.1',int(os.environ['PORT'])),timeout=.5):pass
except OSError:raise SystemExit(1)
PYREADY
  then ready=1;break;fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo "Server not ready";exit 1;}
for i in {1..9};do
 SEED="$SEED" SPLIT_SEED="$SPLIT_SEED" NUM_ROUNDS="$NUM_ROUNDS" PORT="$PORT" \
 RUN_GROUP="$RUN_GROUP" PROPERTY_VALUE="$PROPERTY_VALUE" TARGET_CLIENT="$TARGET_CLIENT" \
 SAMPLE_SIZE="$SAMPLE_SIZE" TARGET_LABEL="$TARGET_LABEL" AGGREGATOR="$AGGREGATOR" \
 OUT_DIR="$RUN/clients/client$i" \
 "$PYTHON" -u "$ROOT/fedproto_client${i}_CNN.py" > "$RUN/process_logs/client${i}.log" 2>&1 &
 pids+=("$!")
done
status=0
deadline=$((SECONDS+${MAX_SECONDS:-28800}))
while :;do
  alive=0
  for pid in "${pids[@]}";do if kill -0 "$pid" 2>/dev/null;then alive=1;fi;done
  ((alive==0)) && break
  if ((SECONDS>=deadline));then echo "Timeout";exit 1;fi
  if ! kill -0 "$server_pid" 2>/dev/null;then echo "Server exited";tail -40 "$RUN/process_logs/server.log";exit 1;fi
  sleep 5
done
for i in "${!pids[@]}";do
  if ! wait "${pids[i]}";then echo "client$((i+1)) failed; inspect $RUN/process_logs/client$((i+1)).log" >&2;status=1;fi
done
((status==0)) || exit 1
RUN="$RUN" NUM_ROUNDS="$NUM_ROUNDS" TARGET_CLIENT="$TARGET_CLIENT" "$PYTHON" - <<'PYVERIFY'
import os,pathlib
r=pathlib.Path(os.environ['RUN']);rounds=int(os.environ['NUM_ROUNDS'])
for i in range(1,10):
 assert (r/'clients'/f'client{i}'/f'client{i}_fedproto_final_metrics.csv').is_file(),f'client{i} final metrics missing'
for rd in range(1,rounds+1):
 for i in range(1,10):
  assert (r/'server'/'observed_client_prototypes'/f'round_{rd:03d}_client{i}.npz').is_file(),f'round{rd} client{i} missing'
assert (r/'clients'/f'client{os.environ.get("TARGET_CLIENT","1")}'/f'privacy_partition_client{os.environ.get("TARGET_CLIENT","1")}.json').is_file()
print("Verified nine clients, all prototype rounds, and property manifest")
PYVERIFY
touch "$RUN/PASS"
echo "PASS $RUN"
