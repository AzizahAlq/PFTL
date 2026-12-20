
#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SEED="${SEED:-64}"
PORT="${PORT:-50168}"
ROUNDS="${ROUNDS:-30}"
PY="${PY:-python}"
MAX_SECONDS="${MAX_SECONDS:-28800}"
NUM_CLIENTS=9

DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_three_datasets}"
if [[ "${PIA_ENABLED:-0}" != "1" ]]; then
    echo "This cleaned launcher is for Property Inference only; use run_property_experiments.py"
    exit 2
fi
: "${RESULTS_DIR:?RESULTS_DIR must identify a property-specific results directory}"
RUN="$ROOT/$RESULTS_DIR/seed_$SEED"

for v in SEED PORT ROUNDS MAX_SECONDS; do
    [[ "${!v}" =~ ^[0-9]+$ ]] || {
        echo "Invalid $v: ${!v}"
        exit 2
    }
done

for module in fedavg_client_CNN.py fedavg_full_model_server.py myproto_pb2.py myproto_pb2_grpc.py; do
    [[ -s "$ROOT/code/$module" ]] || {
        echo "Missing code/$module"
        exit 2
    }
done

"$PY" -m compileall -q "$ROOT/code"

if [[ -f "$RUN/PASS" ]]; then
    "$PY" "$ROOT/scripts/verify_fullmodel.py" "$RUN" "$ROUNDS"
    echo "SKIP verified seed $SEED"
    exit 0
fi

if [[ -e "$RUN" ]]; then
    echo "Existing run; move/backup before rerun: $RUN"
    exit 2
fi

# Validate all 9 datasets before launching the server.
for ((i=1; i<=NUM_CLIENTS; i++)); do
    printf -v suffix '%02d' "$i"
    csv="$DATA_DIR/cic2017_client${suffix}.csv"

    [[ -s "$csv" ]] || {
        echo "Missing or empty dataset: $csv"
        exit 1
    }
    echo "FOUND: $csv"
done

if ss -ltn 2>/dev/null | grep -Eq ":${PORT}[[:space:]]"; then
    echo "Port busy: $PORT"
    exit 2
fi

mkdir -p "$RUN/server"
for ((i=1; i<=NUM_CLIENTS; i++)); do
    mkdir -p "$RUN/client$i"
done

pids=()
server_pid=""

cleanup() {
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export SERVER_CAPTURE_UPDATES=1
export AGG_METHOD=mean
export PROPERTY_INFERENCE=1
export SEED NUM_ROUNDS="$ROUNDS" PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/..:${PYTHONPATH:-}"

export SERVER_ADDRESS="0.0.0.0:$PORT"
export OUT_DIR="$RUN/server"
export MIN_CLIENTS_TO_AGG="$NUM_CLIENTS"

"$PY" -u "$ROOT/code/fedavg_full_model_server.py" \
    > "$RUN/server.log" 2>&1 &
server_pid=$!

sleep 4

kill -0 "$server_pid" 2>/dev/null || {
    tail -40 "$RUN/server.log"
    exit 1
}

for ((i=1; i<=NUM_CLIENTS; i++)); do
    printf -v suffix '%02d' "$i"
    csv="$DATA_DIR/cic2017_client${suffix}.csv"

    (
        export CLIENT_ID="client$i"
        export SERVER_ADDRESS="localhost:$PORT"
        export OUT_DIR="$RUN/client$i"
        export CSV_PATH="$csv"
        export SPLIT_SEED="${SPLIT_SEED:-42}"
        export EPOCHS_PER_ROUND="${EPOCHS_PER_ROUND:-1}"
        export BATCH_SIZE="${BATCH_SIZE:-128}"
        export LR="${LR:-0.001}"

        exec "$PY" -u "$ROOT/code/fedavg_client${i}_CNN.py"
    ) > "$RUN/client$i.log" 2>&1 &

    pids+=("$!")
done

deadline=$((SECONDS + MAX_SECONDS))
status=0

while :; do
    alive=0

    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            alive=1
        fi
    done

    ((alive==0)) && break

    if ((SECONDS>=deadline)); then
        echo "TIMEOUT after $MAX_SECONDS seconds"
        exit 1
    fi

    if ! kill -0 "$server_pid" 2>/dev/null; then
        echo "Aggregator died"
        tail -40 "$RUN/server.log"
        exit 1
    fi

    sleep 5
done

for ((i=1; i<=NUM_CLIENTS; i++)); do
    if wait "${pids[$((i-1))]}"; then
        echo "client$i exit=0"
    else
        echo "client$i failed"
        status=1
    fi
done

((status==0)) || exit 1

"$PY" "$ROOT/scripts/verify_fullmodel.py" "$RUN" "$ROUNDS"

"$PY" - "$RUN/server/server_agg_log.csv" "$ROUNDS" <<'PYROUND'
import csv, sys

with open(sys.argv[1]) as f:
    rows = list(csv.reader(f))[1:]

assert len(rows) == int(sys.argv[2]), (
    f"Expected {sys.argv[2]} aggregation rounds, got {len(rows)}"
)
PYROUND

printf 'seed=%s\nport=%s\nrounds=%s\nclients=%s\nmethod=FedAvg\nstatus=complete\n' \
    "$SEED" "$PORT" "$ROUNDS" "$NUM_CLIENTS" > "$RUN/PASS"

echo "PASS: seed $SEED, full-model FedAvg updates captured for all $NUM_CLIENTS clients"
