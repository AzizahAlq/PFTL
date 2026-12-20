#!/bin/bash
#SBATCH --job-name=PFTL_C2_Property15
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Client2_Configurable_Label/slurm_logs/%x_%j.out
#SBATCH --error=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Client2_Configurable_Label/slurm_logs/%x_%j.err

set -Eeuo pipefail

# ============================================================
# 1. ENVIRONMENT
# ============================================================

ROOT="/nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Client2_Configurable_Label"
VENV="/nfs/aalqahtani/venv"

unset PYTHONHOME PYTHONPATH

source "$VENV/bin/activate"

export PYTHON="$VENV/bin/python"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

# Preserve the CPU execution behavior of the previous
# completed property_05 experiment for comparability.
# Note: This requests a GPU but does not use it.
export CUDA_VISIBLE_DEVICES=-1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1

# ============================================================
# 2. EXPERIMENT SETTINGS — PROPERTY 15 ONLY
# ============================================================

export PRIVACY_EVAL=1
export TARGET_CLIENT=client2
export TARGET_LABEL=2
export NUM_ROUNDS=50

export AGG_METHOD=mean
export GATE_ENABLED=1

export PORT=50061
export SERVER_ADDRESS="127.0.0.1:$PORT"

export PROPERTY_VALUE=1
export PROPERTY_FRACTION=0.15

SEEDS=(64 256 321 456 567 678 789 1024 2048 3141)

CLIENTS=(
    pftl_client1_CNN.py
    pftl_client2_CNN.py
    pftl_client3_CNN.py
    pftl_client4_CNN.py
    pftl_client5_CNN.py
    pftl_client6_CNN.py
    pftl_client7_CNN.py
    pftl_client8_CNN.py
    pftl_client9_CNN.py
)

BASE="$ROOT/results/target_client2/label_2/01_mean/gate_on"
PROPERTY_DIR="$BASE/property_15"

# ============================================================
# 3. INITIAL CHECKS
# ============================================================

cd "$ROOT/code"

for file in PFTL_Aggregator.py "${CLIENTS[@]}"; do
    if [[ ! -f "$file" ]]; then
        echo "ERROR: Missing Python file: $file" >&2
        exit 1
    fi
done

"$PYTHON" -m py_compile PFTL_Aggregator.py "${CLIENTS[@]}"

echo "=============================================="
echo "PFTL CLIENT 2 PROPERTY INFERENCE"
echo "=============================================="
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: $(hostname)"
echo "Target client: $TARGET_CLIENT"
echo "Target label: $TARGET_LABEL"
echo "Property: 1 (15%)"
echo "Aggregation: $AGG_METHOD"
echo "Gate: ON"
echo "Rounds: $NUM_ROUNDS"
echo "Seeds: ${SEEDS[*]}"
echo "Run groups: shadow heldout"
echo "Total planned runs: 20"
echo "Results directory: $PROPERTY_DIR"
echo "TensorFlow device: CPU"
echo "=============================================="

# ============================================================
# 4. PROCESS CLEANUP
# ============================================================

server_pid=""
pids=()

cleanup() {
    for pid in "${pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
    fi

    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done

    if [[ -n "$server_pid" ]]; then
        wait "$server_pid" 2>/dev/null || true
    fi

    pids=()
    server_pid=""
}

trap 'cleanup' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ============================================================
# 5. RUN ONE FEDERATED EXPERIMENT
# ============================================================

run_experiment() {

    local seed="$1"
    local group="$2"

    export SEED="$seed"
    export RUN_GROUP="$group"
    export PROPERTY_VALUE=1

    local RUN_DIR="$PROPERTY_DIR/$group/seed_$seed"

    # Never overwrite completed or incomplete runs.
    if [[ -f "$RUN_DIR/PASS" ]]; then
        if "$PYTHON" "$ROOT/scripts/validate_client2_capture.py" "$RUN_DIR" --rounds "$NUM_ROUNDS"; then
            echo "SKIP validated run: $RUN_DIR"
            return 0
        fi
        echo "ERROR: Legacy PASS without valid privacy capture: $RUN_DIR" >&2
        echo "Keep the old directory; choose a new ROOT or archive it before rerunning." >&2
        return 1
    fi

    if [[ -e "$RUN_DIR" ]]; then
        echo "ERROR: Existing incomplete run: $RUN_DIR" >&2
        echo "Preserving files for inspection." >&2
        return 1
    fi

    mkdir -p "$RUN_DIR/process_logs" "$RUN_DIR/server"

    export OUT_DIR="$RUN_DIR/server"

    echo "=============================================="
    echo "Seed=$seed Group=$group Property=1 (15%)"
    echo "=============================================="

    pids=()
    server_pid=""

    # --------------------------------------------------------
    # Start aggregator
    # --------------------------------------------------------

    SERVER_ADDRESS="0.0.0.0:$PORT" \
        "$PYTHON" -u PFTL_Aggregator.py \
        > "$RUN_DIR/process_logs/server.log" 2>&1 &

    server_pid=$!

    # Wait for server to become reachable.
    local ready=0

    for attempt in $(seq 1 60); do

        if ! kill -0 "$server_pid" 2>/dev/null; then
            echo "ERROR: Aggregator exited." >&2
            tail -40 "$RUN_DIR/process_logs/server.log" >&2
            cleanup
            return 1
        fi

        if "$PYTHON" - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
sock = socket.socket()
sock.settimeout(1)

try:
    sock.connect(("127.0.0.1", port))
except OSError:
    sys.exit(1)
finally:
    sock.close()
PY
        then
            ready=1
            break
        fi

        sleep 2
    done

    if [[ "$ready" != 1 ]]; then
        echo "ERROR: Aggregator not ready." >&2
        cleanup
        return 1
    fi

    echo "Aggregator ready."

    # --------------------------------------------------------
    # Start all 9 clients concurrently
    # --------------------------------------------------------

    for i in "${!CLIENTS[@]}"; do

        local n=$((i + 1))

        "$PYTHON" -u "${CLIENTS[i]}" \
            > "$RUN_DIR/process_logs/client${n}.log" 2>&1 &

        pids+=("$!")

        echo "Started client$n PID=${pids[-1]}"
    done

    # --------------------------------------------------------
    # Wait for all clients
    # --------------------------------------------------------

    local failed=0

    for i in "${!pids[@]}"; do

        local n=$((i + 1))

        if ! wait "${pids[i]}"; then
            echo "ERROR: client$n failed." >&2
            tail -30 "$RUN_DIR/process_logs/client${n}.log" >&2
            failed=1
        else
            echo "Client$n completed."
        fi

    done

    if [[ "$failed" != 0 ]]; then
        cleanup
        return 1
    fi

    # --------------------------------------------------------
    # Stop aggregator
    # --------------------------------------------------------

    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=""
    fi

    pids=()

    # Mark launcher-level completion.
    # This does not independently validate all final metrics.
    if ! "$PYTHON" "$ROOT/scripts/validate_client2_capture.py" "$RUN_DIR" --rounds "$NUM_ROUNDS"; then
        echo "ERROR: Missing or invalid Client 2 privacy updates: $RUN_DIR" >&2
        return 1
    fi
    touch "$RUN_DIR/PASS"

    echo "PASS: Seed=$seed Group=$group Property=1"

    return 0
}

# ============================================================
# 6. RUN ONLY PROPERTY 15
# ============================================================

completed=0
total=20

for seed in "${SEEDS[@]}"; do

    echo ""
    echo "##############################################"
    echo "STARTING SEED $seed — PROPERTY 15%"
    echo "##############################################"

    for group in shadow heldout; do

        if run_experiment "$seed" "$group"; then
            completed=$((completed + 1))
            echo "Progress: $completed/$total"
        else
            echo "FAILED: Seed=$seed Group=$group Property=1" >&2
            exit 1
        fi

    done

    echo "PROPERTY 15 FINISHED FOR SEED $seed"

done

echo "=============================================="
echo "ALL PROPERTY 15 RUNS PROCESSED"
echo "Total runs: $completed/$total"
echo "=============================================="
