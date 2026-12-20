#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${SEED:-64}"; PORT="${PORT:-50058}"; ROUNDS="${ROUNDS:-50}"
PY="${PY:-python}"; DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_two_datasets/ton_iot_10_virtual_clients}"
MAX_SECONDS="${MAX_SECONDS:-14400}"
RUN="$ROOT/results/seed_$SEED"
[[ "$SEED" =~ ^[0-9]+$ && "$PORT" =~ ^[0-9]+$ ]] || exit 2
if [[ -f "$RUN/PASS" ]]; then echo "SKIP $RUN"; exit 0; fi
if [[ -e "$RUN" ]]; then echo "Incomplete run exists: $RUN; move it before retrying"; exit 2; fi
if command -v ss >/dev/null && ss -ltn | grep -Eq ":${PORT}[[:space:]]"; then echo "Port busy";exit 2;fi
mkdir -p "$RUN/server"
for i in {1..9};do mkdir -p "$RUN/client$i";done
clients=(fedproto_client1_MLP.py fedproto_client2_CNN.py fedproto_client3_LSTM.py fedproto_client4_Transformer.py fedproto_client5_MLP.py fedproto_client6_CNN.py fedproto_client7_LSTM.py fedproto_client8_Transformer.py fedproto_client9_MLP.py)
pids=(); server_pid=""
cleanup(){ for pid in "${pids[@]}";do kill "$pid" 2>/dev/null || true;done; [[ -z "$server_pid" ]] || kill "$server_pid" 2>/dev/null || true;wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM
export SEED NUM_ROUNDS="$ROUNDS" PYTHONUNBUFFERED=1
export SERVER_ADDRESS="0.0.0.0:$PORT" OUT_DIR="$RUN/server"
"$PY" -u "$ROOT/code/fedproto_Aggregator.py" > "$RUN/server.log" 2>&1 & server_pid=$!
sleep 5
kill -0 "$server_pid" 2>/dev/null || { tail -40 "$RUN/server.log";exit 1; }
for i in {1..9};do
 csv="$DATA_DIR/ton_iot_client$(printf '%02d' "$i").csv"
 [[ -f "$csv" ]] || { echo "Missing $csv";exit 1; }
 (
 export CLIENT_ID="client$i" SERVER_ADDRESS="localhost:$PORT" OUT_DIR="$RUN/client$i" CSV_PATH="$csv" MIA_ENABLE=1
 exec "$PY" -u "$ROOT/code/${clients[$((i-1))]}"
 ) > "$RUN/client$i.log" 2>&1 & pids+=("$!")
done
deadline=$((SECONDS+MAX_SECONDS))
while :;do
 alive=0
 for pid in "${pids[@]}";do if kill -0 "$pid" 2>/dev/null;then alive=1;fi;done
 ((alive==0)) && break
 if ((SECONDS>=deadline));then echo TIMEOUT;exit 1;fi
 if ! kill -0 "$server_pid" 2>/dev/null;then echo "Server exited prematurely";exit 1;fi
 sleep 5
done
status=0
for pid in "${pids[@]}";do wait "$pid" || status=1;done
((status==0)) || { echo "Client failure";exit 1; }
"$PY" "$ROOT/scripts/validate_run.py" "$RUN" "$ROUNDS"
printf 'seed=%s\nrounds=%s\n' "$SEED" "$ROUNDS" > "$RUN/PASS"
echo "PASS $RUN"
