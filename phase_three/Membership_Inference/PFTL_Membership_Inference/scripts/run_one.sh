#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SEED="${SEED:-64}"; PORT="${PORT:-50057}"; ROUNDS="${ROUNDS:-50}"
PY="${PY:-python}"; MAX_SECONDS="${MAX_SECONDS:-28800}"
DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_two_datasets/ton_iot_10_virtual_clients}"
RUN="$ROOT/results/seed_$SEED"
for v in SEED PORT ROUNDS MAX_SECONDS; do
    [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "Invalid $v: ${!v}"; exit 2; }
done
# Preflight: detect missing shared modules before launching nine clients.
for module in fl_attacks.py mia_shared_layer.py myproto_pb2.py myproto_pb2_grpc.py; do
    [[ -s "$ROOT/code/$module" ]] || { echo "Missing code/$module" >&2; exit 2; }
done
for f in pftl_client1_MLP.py pftl_client2_CNN.py pftl_client3_LSTM.py pftl_client4_Transformer.py pftl_client5_MLP.py pftl_client6_CNN.py pftl_client7_LSTM.py pftl_client8_Transformer.py pftl_client9_MLP.py; do
    [[ -s "$ROOT/code/$f" ]] || { echo "Missing code/$f" >&2; exit 2; }
done
"$PY" -m compileall -q "$ROOT/code" || { echo "Python syntax validation failed" >&2; exit 2; }
if [[ -f "$RUN/PASS" ]]; then
    if "$PY" "$ROOT/scripts/verify_mia.py" --run "$RUN"; then
        echo "SKIP fully verified seed $SEED"; exit 0
    fi
    echo "Existing PASS is not MIA-verified; preserve and inspect: $RUN"; exit 2
fi
if [[ -e "$RUN" ]]; then echo "Existing run; move/backup before rerun: $RUN"; exit 2; fi
if ss -ltn 2>/dev/null | grep -Eq ":${PORT}[[:space:]]"; then echo "Port busy: $PORT"; exit 2; fi
mkdir -p "$RUN/server"
for i in {1..9}; do mkdir -p "$RUN/client$i"; done
clients=(pftl_client1_MLP.py pftl_client2_CNN.py pftl_client3_LSTM.py pftl_client4_Transformer.py pftl_client5_MLP.py pftl_client6_CNN.py pftl_client7_LSTM.py pftl_client8_Transformer.py pftl_client9_MLP.py)
pids=(); server_pid=""
cleanup(){
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; fi
    wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export SEED NUM_ROUNDS="$ROUNDS" PYTHONUNBUFFERED=1
export SERVER_ADDRESS="0.0.0.0:$PORT" OUT_DIR="$RUN/server" MIN_CLIENTS_TO_AGG=9
"$PY" -u "$ROOT/code/PTFL_Aggregator.py" > "$RUN/server.log" 2>&1 & server_pid=$!
sleep 4
kill -0 "$server_pid" 2>/dev/null || { tail -40 "$RUN/server.log"; exit 1; }
for i in {1..9}; do
    f="${clients[$((i-1))]}"; csv="$DATA_DIR/ton_iot_client$(printf '%02d' "$i").csv"
    [[ -f "$csv" ]] || { echo "Missing dataset: $csv"; exit 1; }
    (
        export CLIENT_ID="client$i" SERVER_ADDRESS="localhost:$PORT" OUT_DIR="$RUN/client$i" CSV_PATH="$csv"
        export IS_MALICIOUS=0 LABEL_FLIP_RATE=0 LABEL_ATTACK=none UPDATE_ATTACK=none ATTACK_CONDITION=clean
        export GATE_ENABLED=1 AGG_RULE=fedavg
        export MIA_ENABLE=1 MIA_KEEP_EVERY="${MIA_KEEP_EVERY:-5}" MIA_N_PER_SIDE="${MIA_N_PER_SIDE:-2000}"
        export MIA_FULL_MODEL=1 MIA_FULL_BATCH="${MIA_FULL_BATCH:-16}"
        exec "$PY" -u "$ROOT/code/$f"
    ) > "$RUN/client$i.log" 2>&1 & pids+=("$!")
done
deadline=$((SECONDS + MAX_SECONDS)); status=0
while :; do
    alive=0
    for pid in "${pids[@]}"; do if kill -0 "$pid" 2>/dev/null; then alive=1; fi; done
    ((alive==0)) && break
    if ((SECONDS>=deadline)); then echo "TIMEOUT after $MAX_SECONDS seconds"; exit 1; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then echo "Aggregator died"; tail -40 "$RUN/server.log"; exit 1; fi
    sleep 5
done
for i in {1..9}; do
    if wait "${pids[$((i-1))]}"; then echo "client$i exit=0"; else echo "client$i failed"; status=1; fi
done
((status==0)) || exit 1
"$PY" "$ROOT/scripts/verify_mia.py" --run "$RUN" || exit 1
printf 'seed=%s\nport=%s\nrounds=%s\ngate=on\nmia=enabled\nstatus=complete\n' "$SEED" "$PORT" "$ROUNDS" > "$RUN/PASS"
echo "PASS: seed $SEED, all 45 MIA results verified"
