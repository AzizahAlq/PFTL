#!/usr/bin/env bash

set -u
set -o pipefail

cd "$(dirname "$0")" || exit 1

PYTHON="${PYTHON:-python3.10}"

SEEDS=(
    32 123 12 999 308 5 77 45 101 190
    17 42 88 202 314 512 777 888 2026 4096
    7 21 55 66 111 256 333 444 1024 2048
)

NUM_CLIENTS=6
PORT=50051
SERVER_FILE="aggregator_pftl.py"

mkdir -p batch_logs_pftl
mkdir -p logs/pftl_gamma_0.30000000000000004

# Initialize these BEFORE installing the trap.
# This is safer with macOS Bash 3.2 + set -u.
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


# ============================================================
# REQUIRED FILES
# ============================================================

if [[ ! -f "$SERVER_FILE" ]]; then
    echo "ERROR: Missing $SERVER_FILE"
    exit 1
fi

for CLIENT_ID in 1 2 3 4 5 6; do
    if [[ ! -f "client${CLIENT_ID}_pftl.py" ]]; then
        echo "ERROR: Missing client${CLIENT_ID}_pftl.py"
        exit 1
    fi
done


# ============================================================
# START
# ============================================================

echo
echo "============================================================"
echo " PFTL 30-SEED BATCH"
echo "============================================================"
echo "Python      : $PYTHON"
echo "Clients     : $NUM_CLIENTS"
echo "Port        : $PORT"
echo "Seeds       : ${#SEEDS[@]}"
echo "Working dir : $(pwd)"
echo "============================================================"

SEED_INDEX=0


# ============================================================
# RUN ALL 30 SEEDS
# ============================================================

for SEED_VALUE in "${SEEDS[@]}"; do

    SEED_INDEX=$((SEED_INDEX + 1))

    echo
    echo "============================================================"
    echo " PFTL SEED ${SEED_VALUE} | ${SEED_INDEX}/${#SEEDS[@]}"
    echo "============================================================"

    export SEED="$SEED_VALUE"
    export NUM_CLIENTS="$NUM_CLIENTS"
    export PORT="$PORT"

    SERVER_LOG="batch_logs_pftl/server_seed_${SEED_VALUE}.log"

    # --------------------------------------------------------
    # Start fresh aggregator
    # --------------------------------------------------------

    "$PYTHON" "$SERVER_FILE" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!

    echo "Aggregator PID: $SERVER_PID"
    echo "Waiting for aggregator on port ${PORT}..."

    SERVER_READY=0
    ATTEMPT=1

    while [[ "$ATTEMPT" -le 30 ]]; do

        # Check that aggregator is still alive
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo
            echo "ERROR: Aggregator exited before clients started."
            echo "----- server log -----"
            cat "$SERVER_LOG"
            echo "----------------------"
            exit 1
        fi

        # Check port
        if command -v nc >/dev/null 2>&1; then

            if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then
                SERVER_READY=1
                break
            fi

        else
            # nc not installed: give server time to initialize
            sleep 3
            SERVER_READY=1
            break
        fi

        sleep 1
        ATTEMPT=$((ATTEMPT + 1))
    done


    if [[ "$SERVER_READY" -ne 1 ]]; then
        echo
        echo "ERROR: Aggregator did not become ready on port ${PORT}."
        echo "----- server log -----"
        cat "$SERVER_LOG"
        echo "----------------------"
        exit 1
    fi


    echo "Aggregator ready."
    echo "Starting all 6 PFTL clients..."


    # --------------------------------------------------------
    # Start all 6 clients
    # --------------------------------------------------------

    CLIENT_PIDS=()

    for CLIENT_ID in 1 2 3 4 5 6; do

        CLIENT_LOG="batch_logs_pftl/client${CLIENT_ID}_seed_${SEED_VALUE}.log"

        "$PYTHON" "client${CLIENT_ID}_pftl.py" \
            > "$CLIENT_LOG" 2>&1 &

        # IMPORTANT:
        # Store $! directly.
        # Do NOT use CLIENT_PIDS[-1] because macOS Bash 3.2
        # does not support negative array indexing.
        CLIENT_PID=$!
        CLIENT_PIDS+=("$CLIENT_PID")

        echo "Started client${CLIENT_ID} PID=${CLIENT_PID}"

    done


    # --------------------------------------------------------
    # Wait for all clients
    # --------------------------------------------------------

    FAILED=0
    IDX=0

    while [[ "$IDX" -lt "${#CLIENT_PIDS[@]}" ]]; do

        CLIENT_ID=$((IDX + 1))
        CLIENT_PID="${CLIENT_PIDS[$IDX]}"

        if wait "$CLIENT_PID"; then

            echo "client${CLIENT_ID} completed for seed ${SEED_VALUE}."

        else

            echo
            echo "ERROR: client${CLIENT_ID} failed for seed ${SEED_VALUE}."
            echo "Log:"
            echo "batch_logs_pftl/client${CLIENT_ID}_seed_${SEED_VALUE}.log"

            FAILED=1

        fi

        IDX=$((IDX + 1))

    done


    # --------------------------------------------------------
    # Stop aggregator after all clients finish
    # --------------------------------------------------------

    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi

    SERVER_PID=""
    CLIENT_PIDS=()


    # --------------------------------------------------------
    # Stop batch if any client failed
    # --------------------------------------------------------

    if [[ "$FAILED" -ne 0 ]]; then

        echo
        echo "============================================================"
        echo " SEED ${SEED_VALUE} FAILED"
        echo "============================================================"
        echo
        echo "Stopping PFTL batch because the seed did not complete cleanly."
        echo
        echo "Check:"
        echo "batch_logs_pftl/"
        echo

        exit 1

    fi


    # --------------------------------------------------------
    # Show current CSV status
    # --------------------------------------------------------

    echo
    echo "Current 30-seed CSV status:"

    for CLIENT_ID in 1 2 3 4 5 6; do

        FINAL_CSV="logs/pftl_gamma_0.30000000000000004/client${CLIENT_ID}_PFTL_30seeds_final.csv"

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


# ============================================================
# FINISHED
# ============================================================

echo
echo "============================================================"
echo " ALL 30 PFTL SEEDS COMPLETED"
echo "============================================================"

echo
echo "Final per-client CSVs:"
echo "  logs/pftl_gamma_0.30000000000000004/"

echo
echo "Detailed run logs:"
echo "  batch_logs_pftl/"

echo
echo "Per-seed aggregator state/logs:"
echo "  agg_pftl_shared_dense/seed_<SEED>/"

echo
echo "============================================================"