#!/usr/bin/env bash
set -u
set -o pipefail

cd "$(dirname "$0")" || exit 1

PYTHON="${PYTHON:-python3.10}"
SEEDS=(32 123 12 999 308 5 77 45 101 190 17 42 88 202 314 512 777 888 2026 4096 7 21 55 66 111 256 333 444 1024 2048)
NUM_CLIENTS=6
PORT="${PORT:-50051}"
SERVER_FILE="aggregator_fedclassavg.py"

mkdir -p batch_logs_fedclassavg
mkdir -p logs/fedclassavg_clf_only

CLIENT_PIDS=()
SERVER_PID=""

cleanup() {
    local pid
    for pid in "${CLIENT_PIDS[@]}"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done

    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

if [[ ! -f "$SERVER_FILE" ]]; then
    echo "ERROR: Missing $SERVER_FILE"
    exit 1
fi

for CLIENT_ID in 1 2 3 4 5 6; do
    if [[ ! -f "client${CLIENT_ID}_fedclassavg.py" ]]; then
        echo "ERROR: Missing client${CLIENT_ID}_fedclassavg.py"
        exit 1
    fi
done

echo
echo "============================================================"
echo " FEDCLASSAVG 30-SEED BATCH"
echo "============================================================"
echo "Python      : $PYTHON"
echo "Clients     : $NUM_CLIENTS"
echo "Port        : $PORT"
echo "Seeds       : ${#SEEDS[@]}"
echo "Working dir : $(pwd)"
echo "============================================================"

SEED_INDEX=0

for SEED_VALUE in "${SEEDS[@]}"; do
    SEED_INDEX=$((SEED_INDEX + 1))

    echo
    echo "============================================================"
    echo " FEDCLASSAVG SEED ${SEED_VALUE} | ${SEED_INDEX}/${#SEEDS[@]}"
    echo "============================================================"

    export SEED="$SEED_VALUE"
    export NUM_CLIENTS="$NUM_CLIENTS"
    export PORT="$PORT"

    SERVER_LOG="batch_logs_fedclassavg/server_seed_${SEED_VALUE}.log"

    "$PYTHON" "$SERVER_FILE" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!

    echo "Aggregator PID: $SERVER_PID"
    echo "Waiting for aggregator on port ${PORT}..."

    SERVER_READY=0
    ATTEMPT=1

    while [[ "$ATTEMPT" -le 30 ]]; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "ERROR: Aggregator exited before clients started."
            echo "----- server log -----"
            cat "$SERVER_LOG"
            echo "----------------------"
            exit 1
        fi

        if command -v nc >/dev/null 2>&1; then
            if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then
                SERVER_READY=1
                break
            fi
        else
            sleep 3
            SERVER_READY=1
            break
        fi

        sleep 1
        ATTEMPT=$((ATTEMPT + 1))
    done

    if [[ "$SERVER_READY" -ne 1 ]]; then
        echo "ERROR: Aggregator did not become ready on port ${PORT}."
        cat "$SERVER_LOG"
        exit 1
    fi

    echo "Aggregator ready."
    echo "Starting all 6 FedClassAvg clients..."

    CLIENT_PIDS=()

    for CLIENT_ID in 1 2 3 4 5 6; do
        CLIENT_LOG="batch_logs_fedclassavg/client${CLIENT_ID}_seed_${SEED_VALUE}.log"

        "$PYTHON" "client${CLIENT_ID}_fedclassavg.py" > "$CLIENT_LOG" 2>&1 &
        CLIENT_PID=$!
        CLIENT_PIDS+=("$CLIENT_PID")

        echo "Started client${CLIENT_ID} PID=${CLIENT_PID}"
    done

    FAILED=0
    IDX=0

    while [[ "$IDX" -lt "${#CLIENT_PIDS[@]}" ]]; do
        CLIENT_ID=$((IDX + 1))
        CLIENT_PID="${CLIENT_PIDS[$IDX]}"

        if wait "$CLIENT_PID"; then
            echo "client${CLIENT_ID} completed for seed ${SEED_VALUE}."
        else
            echo "ERROR: client${CLIENT_ID} failed for seed ${SEED_VALUE}."
            echo "See batch_logs_fedclassavg/client${CLIENT_ID}_seed_${SEED_VALUE}.log"
            FAILED=1
        fi

        IDX=$((IDX + 1))
    done

    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi

    SERVER_PID=""
    CLIENT_PIDS=()

    if [[ "$FAILED" -ne 0 ]]; then
        echo "Stopping FedClassAvg batch because seed ${SEED_VALUE} did not complete cleanly."
        exit 1
    fi

    echo
    echo "Current 30-seed CSV status:"

    for CLIENT_ID in 1 2 3 4 5 6; do
        FINAL_CSV="logs/fedclassavg_clf_only/client${CLIENT_ID}_FedClassAvg_30seeds_final.csv"

        if [[ -f "$FINAL_CSV" ]]; then
            ROW_COUNT=$(awk 'END {print NR-1}' "$FINAL_CSV")
            echo "  client${CLIENT_ID}: ${ROW_COUNT}/30 rows"
        else
            echo "  client${CLIENT_ID}: final CSV not found"
        fi
    done

    echo
    echo "Seed ${SEED_VALUE} completed successfully."
done

echo
echo "============================================================"
echo " ALL 30 FEDCLASSAVG SEEDS COMPLETED"
echo "============================================================"
echo "Final per-client CSVs:"
echo "  logs/fedclassavg_clf_only/"
echo
echo "Detailed run logs:"
echo "  batch_logs_fedclassavg/"
echo
echo "Per-seed aggregator state/logs:"
echo "  agg_fedclassavg_clf_only/seed_<SEED>/"
echo "============================================================"
