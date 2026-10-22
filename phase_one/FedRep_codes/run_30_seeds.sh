#!/usr/bin/env bash

set -u
set -o pipefail

# ============================================================
# FEDREP - RUN ALL 30 SEEDS
#
# For every seed:
#   1. Export SEED
#   2. Start a fresh FedRep aggregator
#   3. Wait until port 50051 is ready
#   4. Start all 6 clients in parallel
#   5. Wait for all clients
#   6. Stop the aggregator
#   7. Move to the next seed
#
# IMPORTANT:
# - Client final 30-seed CSV files are NEVER deleted here.
# - Only temporary SERVER state is reset between seeds.
# ============================================================


# ============================================================
# WORKING DIRECTORY
# ============================================================

# Always run from the directory containing this script.
cd "$(dirname "$0")" || exit 1


# ============================================================
# CONFIGURATION
# ============================================================

PYTHON="${PYTHON:-python3.10}"

SEEDS=(
    32
    123
    12
    999
    308
    5
    77
    45
    101
    190
    17
    42
    88
    202
    314
    512
    777
    888
    2026
    4096
    7
    21
    55
    66
    111
    256
    333
    444
    1024
    2048
)

NUM_CLIENTS=6
PORT=50051

SERVER_FILE="aggregator_fedrep.py"

mkdir -p batch_logs
mkdir -p logs/fedrep_repr_shared_head_private


# ============================================================
# CLEANUP
# ============================================================

cleanup() {

    if [[ -n "${SERVER_PID:-}" ]]; then

        if kill -0 "$SERVER_PID" 2>/dev/null; then

            echo "Stopping FedRep server PID ${SERVER_PID}..."

            kill "$SERVER_PID" 2>/dev/null || true
            wait "$SERVER_PID" 2>/dev/null || true

        fi

        unset SERVER_PID
    fi
}

trap cleanup EXIT INT TERM


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

if [[ ! -f "$SERVER_FILE" ]]; then

    echo "ERROR: Cannot find:"
    echo "  $SERVER_FILE"
    exit 1

fi


for CLIENT_ID in 1 2 3 4 5 6; do

    CLIENT_FILE="client${CLIENT_ID}_fedrep.py"

    if [[ ! -f "$CLIENT_FILE" ]]; then

        echo "ERROR: Cannot find:"
        echo "  $CLIENT_FILE"
        exit 1

    fi

done


# ============================================================
# SHOW CONFIGURATION
# ============================================================

echo
echo "============================================================"
echo " FEDREP 30-SEED BATCH"
echo "============================================================"
echo "Python      : $PYTHON"
echo "Clients     : $NUM_CLIENTS"
echo "Port        : $PORT"
echo "Seeds       : ${#SEEDS[@]}"
echo "Working dir : $(pwd)"
echo "============================================================"


# ============================================================
# RUN ALL SEEDS
# ============================================================

SEED_INDEX=0

for SEED_VALUE in "${SEEDS[@]}"; do

    SEED_INDEX=$((SEED_INDEX + 1))

    echo
    echo "============================================================"
    echo " FEDREP SEED ${SEED_VALUE}"
    echo " RUN ${SEED_INDEX}/${#SEEDS[@]}"
    echo "============================================================"


    # --------------------------------------------------------
    # Export current seed
    # --------------------------------------------------------

    export SEED="$SEED_VALUE"
    export NUM_CLIENTS="$NUM_CLIENTS"
    export PORT="$PORT"

    echo "SEED=${SEED}"


    # --------------------------------------------------------
    # Reset ONLY server state
    #
    # DO NOT delete anything inside:
    # logs/fedrep_repr_shared_head_private/
    #
    # The client final CSV files must accumulate all 30 seeds.
    # --------------------------------------------------------

    rm -f aggregated_shared.pkl
    rm -f aggregator_comm_log.csv


    # --------------------------------------------------------
    # Make sure no server from the previous seed is still alive
    # --------------------------------------------------------

    if [[ -n "${SERVER_PID:-}" ]]; then

        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true

        unset SERVER_PID

    fi


    # --------------------------------------------------------
    # START SERVER
    # --------------------------------------------------------

    SERVER_LOG="batch_logs/server_seed_${SEED_VALUE}.log"

    echo "Starting aggregator..."

    "$PYTHON" "$SERVER_FILE" \
        > "$SERVER_LOG" 2>&1 &

    SERVER_PID=$!

    echo "Server PID: $SERVER_PID"


    # --------------------------------------------------------
    # WAIT UNTIL SERVER IS READY
    # --------------------------------------------------------

    echo "Waiting for aggregator on port ${PORT}..."

    SERVER_READY=0

    for ATTEMPT in {1..30}; do

        # First make sure the server process has not crashed.
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then

            echo
            echo "ERROR: Aggregator exited before clients started."
            echo
            echo "Server log:"
            echo "------------------------------------------------------------"

            cat "$SERVER_LOG"

            echo "------------------------------------------------------------"

            exit 1

        fi


        # Check whether port 50051 is listening.
        if command -v nc >/dev/null 2>&1; then

            if nc -z 127.0.0.1 "$PORT" >/dev/null 2>&1; then

                SERVER_READY=1
                break

            fi

        else

            # nc is normally available on macOS.
            # If not available, use a short fallback delay.
            sleep 3
            SERVER_READY=1
            break

        fi

        sleep 1

    done


    if [[ "$SERVER_READY" -ne 1 ]]; then

        echo
        echo "ERROR: Aggregator did not become ready on port ${PORT}."
        echo
        echo "Server log:"
        echo "------------------------------------------------------------"

        cat "$SERVER_LOG"

        echo "------------------------------------------------------------"

        cleanup
        exit 1

    fi


    echo "Aggregator ready."


    # --------------------------------------------------------
    # START ALL 6 CLIENTS
    # --------------------------------------------------------

    echo
    echo "Starting 6 clients for seed ${SEED_VALUE}..."

    CLIENT_PIDS=()

    for CLIENT_ID in 1 2 3 4 5 6; do

        CLIENT_FILE="client${CLIENT_ID}_fedrep.py"

        CLIENT_LOG="batch_logs/client${CLIENT_ID}_seed_${SEED_VALUE}.log"

        "$PYTHON" "$CLIENT_FILE" \
            > "$CLIENT_LOG" 2>&1 &

        CLIENT_PID=$!

        CLIENT_PIDS+=("$CLIENT_PID")

        echo \
            "Started client${CLIENT_ID} " \
            "PID=${CLIENT_PID}"

    done


    # --------------------------------------------------------
    # WAIT FOR ALL CLIENTS
    # --------------------------------------------------------

    FAILED=0

    echo
    echo "Waiting for clients to finish..."


    for IDX in "${!CLIENT_PIDS[@]}"; do

        CLIENT_ID=$((IDX + 1))
        CLIENT_PID="${CLIENT_PIDS[$IDX]}"

        if wait "$CLIENT_PID"; then

            echo \
                "client${CLIENT_ID} completed " \
                "for seed ${SEED_VALUE}."

        else

            echo
            echo "ERROR:"
            echo \
                "client${CLIENT_ID} failed " \
                "for seed ${SEED_VALUE}."

            echo \
                "Log: batch_logs/"\
"client${CLIENT_ID}_seed_${SEED_VALUE}.log"

            FAILED=1

        fi

    done


    # --------------------------------------------------------
    # STOP SERVER FOR THIS SEED
    # --------------------------------------------------------

    echo
    echo "Stopping aggregator for seed ${SEED_VALUE}..."

    if kill -0 "$SERVER_PID" 2>/dev/null; then

        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true

    fi

    unset SERVER_PID


    # --------------------------------------------------------
    # STOP ENTIRE BATCH IF ANY CLIENT FAILED
    # --------------------------------------------------------

    if [[ "$FAILED" -ne 0 ]]; then

        echo
        echo "============================================================"
        echo " BATCH STOPPED"
        echo "============================================================"
        echo "Seed ${SEED_VALUE} did not complete cleanly."
        echo
        echo "Check:"
        echo "  batch_logs/client*_seed_${SEED_VALUE}.log"
        echo "  ${SERVER_LOG}"
        echo "============================================================"

        exit 1

    fi


    # --------------------------------------------------------
    # VERIFY FINAL CSV ROW COUNTS
    # --------------------------------------------------------

    echo
    echo "Current final CSV status:"

    for CLIENT_ID in 1 2 3 4 5 6; do

        FINAL_CSV="logs/fedrep_repr_shared_head_private/client${CLIENT_ID}_FedRep_30seeds_final.csv"

        if [[ -f "$FINAL_CSV" ]]; then

            # subtract header
            ROW_COUNT=$(
                awk 'END {print NR-1}' "$FINAL_CSV"
            )

            echo \
                "  client${CLIENT_ID}: " \
                "${ROW_COUNT}/30 seeds saved"

        else

            echo \
                "  client${CLIENT_ID}: " \
                "final CSV not found"

        fi

    done


    echo
    echo "============================================================"
    echo " SEED ${SEED_VALUE} COMPLETED SUCCESSFULLY"
    echo " Progress: ${SEED_INDEX}/${#SEEDS[@]}"
    echo "============================================================"

done


# ============================================================
# FINAL SUMMARY
# ============================================================

echo
echo "============================================================"
echo " ALL 30 FEDREP SEEDS COMPLETED"
echo "============================================================"

echo
echo "Final per-client CSVs:"
echo
echo "  logs/fedrep_repr_shared_head_private/"
echo

for CLIENT_ID in 1 2 3 4 5 6; do

    FINAL_CSV="logs/fedrep_repr_shared_head_private/client${CLIENT_ID}_FedRep_30seeds_final.csv"

    if [[ -f "$FINAL_CSV" ]]; then

        ROW_COUNT=$(
            awk 'END {print NR-1}' "$FINAL_CSV"
        )

        echo \
            "client${CLIENT_ID}: " \
            "${ROW_COUNT}/30 rows"

    else

        echo \
            "client${CLIENT_ID}: " \
            "MISSING FINAL CSV"

    fi

done


echo
echo "Detailed execution logs:"
echo
echo "  batch_logs/"
echo

echo "============================================================"
echo " FEDREP BATCH FINISHED"
echo "============================================================"