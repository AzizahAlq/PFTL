#!/bin/bash
#SBATCH --job-name=PFTL_PIA_GPU
#SBATCH --partition=main
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --chdir=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FPTL_Property_Inference_new
#SBATCH --output=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FPTL_Property_Inference_new/slurm_logs/%x_%j.out
#SBATCH --error=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FPTL_Property_Inference_new/slurm_logs/%x_%j.err

set -Eeuo pipefail

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT="/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FPTL_Property_Inference_new"
CODE="$ROOT/code"
PYTHON="/nfs/aalqahtani/venv/bin/python"

cd "$ROOT"
mkdir -p "$ROOT/slurm_logs" "$ROOT/results"

echo "=================================================="
echo "PFTL PROPERTY INFERENCE — GPU"
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node: $(hostname)"
echo "Working directory: $(pwd)"
echo "Project: $ROOT"
echo "=================================================="

if [[ ! -x "$PYTHON" ]]; then
    echo "ERROR: Python environment not found: $PYTHON"
    exit 1
fi

export PYTHON
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"

# ============================================================
# 2. GPU CONFIGURATION
# ============================================================

# Respect the GPU allocated by SLURM.
# Do not overwrite CUDA_VISIBLE_DEVICES with a physical GPU ID.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TF_FORCE_GPU_ALLOW_GROWTH=true

# Used only if client Python code implements this variable.
export TF_CLIENT_GPU_MB=2200

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-SLURM default}"

nvidia-smi || {
    echo "ERROR: GPU unavailable"
    exit 1
}

"$PYTHON" - <<'PYGPU'
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow GPUs:", gpus, flush=True)

if not gpus:
    raise SystemExit("ERROR: GPU-only job has no TensorFlow GPU")

for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as exc:
        print("Memory growth:", exc, flush=True)
PYGPU

# ============================================================
# 3. EXPERIMENT CONFIGURATION
# ============================================================

export NUM_ROUNDS=50
export DATA_SPLIT_SEED=123
export PORT=50051

export AGG_METHOD=mean
export GATE_ENABLED=1

export MIN_CLIENTS_TO_AGG=9
export TRIM_COUNT=1
export PRIVACY_EVAL=1

export IS_MALICIOUS=0
export ATTACK_CONDITION=clean
export ATTACK_FRACTION=0
export LABEL_FLIP_RATE=0

export EXP5_ROOT="$ROOT"

SEEDS=(
    64 256 321 456 567
    678 789 1024 2048 3141
)

CLIENTS=(
    pftl_client1_MLP.py
    pftl_client2_CNN.py
    pftl_client3_LSTM.py
    pftl_client4_Transformer.py
    pftl_client5_MLP.py
    pftl_client6_CNN.py
    pftl_client7_LSTM.py
    pftl_client8_Transformer.py
    pftl_client9_MLP.py
)

ARCH=(
    mlp cnn lstm transformer mlp
    cnn lstm transformer mlp
)

# ============================================================
# 4. VALIDATE PYTHON FILES
# ============================================================

cd "$CODE"

"$PYTHON" -m py_compile \
    PFTL_Aggregator.py \
    privacy_property.py \
    "${CLIENTS[@]}"

echo "Python syntax validation passed."

# ============================================================
# 5. PROCESS CLEANUP
# ============================================================

SERVER_PID=""
PIDS=()

cleanup() {
    local pid

    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done

    if [[ -n "$SERVER_PID" ]]; then
        kill "$SERVER_PID" 2>/dev/null || true
    fi

    for pid in "${PIDS[@]}"; do
        wait "$pid" 2>/dev/null || true
    done

    if [[ -n "$SERVER_PID" ]]; then
        wait "$SERVER_PID" 2>/dev/null || true
    fi

    PIDS=()
    SERVER_PID=""
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ============================================================
# 6. RUN ONE EXPERIMENT
# ============================================================

run_one() {

    local seed="$1"
    local group="$2"
    local property="$3"

    local prop_dir
    local RUN_DIR
    local n i pid
    local ready=0
    local rc=0

    if [[ "$property" == "0" ]]; then
        prop_dir="property_05"
    else
        prop_dir="property_15"
    fi

    RUN_DIR="$ROOT/results/01_mean/gate_on/$prop_dir/$group/seed_$seed"

    echo
    echo "=================================================="
    echo "SEED=$seed"
    echo "GROUP=$group"
    echo "PROPERTY=$property ($prop_dir)"
    echo "RUN_DIR=$RUN_DIR"
    echo "=================================================="

    # Preserve previously completed runs.
    if [[ -f "$RUN_DIR/PASS" ]]; then
        echo "SKIP: Previously completed $RUN_DIR"
        return 0
    fi

    # Do not overwrite incomplete experiment evidence.
    if [[ -e "$RUN_DIR" ]]; then
        echo "ERROR: Existing incomplete directory:"
        echo "$RUN_DIR"
        echo "Inspect its logs before retrying."
        return 1
    fi

    mkdir -p \
        "$RUN_DIR/server" \
        "$RUN_DIR/process_logs" \
        "$RUN_DIR/clients"

    export SEED="$seed"
    export RUN_GROUP="$group"
    export PROPERTY_VALUE="$property"
    export PYTHONHASHSEED="$seed"

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYCONF'
import json
import os
from pathlib import Path

keys = (
    "SEED",
    "RUN_GROUP",
    "PROPERTY_VALUE",
    "NUM_ROUNDS",
    "DATA_SPLIT_SEED",
    "AGG_METHOD",
    "GATE_ENABLED",
)

config = {k: os.environ[k] for k in keys}
config.update({
    "target_client": "client1",
    "device": "GPU",
    "num_clients": 9,
})

path = Path(os.environ["RUN_DIR"]) / "run_config.json"
path.write_text(json.dumps(config, indent=2))
print("Saved:", path)
PYCONF

    # --------------------------------------------------------
    # Start aggregator
    # --------------------------------------------------------

    echo "Starting aggregator..."

    SERVER_ADDRESS="0.0.0.0:$PORT" \
    OUT_DIR="$RUN_DIR/server" \
    "$PYTHON" -u PFTL_Aggregator.py \
        > "$RUN_DIR/process_logs/server.log" 2>&1 &

    SERVER_PID=$!

    # Wait for aggregator to accept connections.
    for ((i=0; i<120; i++)); do

        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "ERROR: Aggregator exited."
            tail -60 "$RUN_DIR/process_logs/server.log"
            rc=1
            break
        fi

        if "$PYTHON" - "$PORT" <<'PYCHECKPORT'
import socket
import sys

port = int(sys.argv[1])

try:
    with socket.create_connection(
        ("127.0.0.1", port),
        timeout=0.5,
    ):
        pass
except OSError:
    raise SystemExit(1)
PYCHECKPORT
        then
            ready=1
            break
        fi

        sleep 1
    done

    if ((ready == 0)); then
        echo "ERROR: Aggregator did not become ready."
        rc=1
    fi

    # --------------------------------------------------------
    # Start nine clients
    # --------------------------------------------------------

    PIDS=()

    if ((rc == 0)); then

        echo "Aggregator ready. Starting nine clients."

        for i in "${!CLIENTS[@]}"; do

            n=$((i+1))

            CLIENT_DIR="$RUN_DIR/clients/client${n}_${ARCH[i]}"

            mkdir -p "$CLIENT_DIR"

            SERVER_ADDRESS="127.0.0.1:$PORT" \
            CLIENT_ID="client$n" \
            OUT_DIR="$CLIENT_DIR" \
            "$PYTHON" -u "${CLIENTS[i]}" \
                > "$RUN_DIR/process_logs/client${n}.log" 2>&1 &

            PIDS+=("$!")

            echo "Started client$n (${ARCH[i]}) PID=${PIDS[-1]}"

        done

        # Wait for every client, recording failures.
        for i in "${!PIDS[@]}"; do

            n=$((i+1))

            if ! wait "${PIDS[i]}"; then
                echo "ERROR: client$n failed."
                echo "Log: $RUN_DIR/process_logs/client${n}.log"
                rc=1
            fi

        done

    fi

    # Stop aggregator and any remaining clients.
    cleanup

    if ((rc != 0)); then
        echo "FAILED: seed=$seed group=$group property=$property"
        return 1
    fi

    # ========================================================
    # 7. VERIFY EXPERIMENT OUTPUTS
    # ========================================================

    RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYVERIFY'
import csv
import os
from pathlib import Path

r = Path(os.environ["RUN_DIR"])
expected = int(os.environ["NUM_ROUNDS"])

arch = (
    "mlp",
    "cnn",
    "lstm",
    "transformer",
    "mlp",
    "cnn",
    "lstm",
    "transformer",
    "mlp",
)

# Verify final client metrics.
for n, a in enumerate(arch, 1):

    path = (
        r / "clients" / f"client{n}_{a}"
        / f"client{n}_pftl_final_metrics.csv"
    )

    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing client metrics: {path}")

# Verify aggregation rounds.
path = r / "server" / "server_agg_log.csv"

if not path.is_file():
    raise SystemExit(f"Missing server log: {path}")

with path.open(newline="") as f:
    rows = list(csv.DictReader(f))

rounds = [
    int(row["server_round_after_agg"])
    for row in rows
]

if rounds != list(range(1, expected + 1)):
    raise SystemExit(
        f"Unexpected aggregation rounds: {rounds}"
    )

if any(
    int(row["num_clients_used"]) != 9
    for row in rows
):
    raise SystemExit(
        "Not all aggregation rounds used nine clients."
    )

# Verify target-client property partition.
path = (
    r / "clients" / "client1_mlp"
    / "privacy_partition_client1.json"
)

if not path.exists():
    raise SystemExit(
        f"Target property partition missing: {path}"
    )

# Verify captured shared updates.
captures = list(
    (r / "server" / "privacy_client_updates")
    .glob("*.npz")
)

expected_captures = expected * 9

if len(captures) != expected_captures:
    raise SystemExit(
        f"Expected {expected_captures} updates, "
        f"found {len(captures)}"
    )

print(
    "PASS: 9 clients, 50 rounds, "
    "property partition and 450 updates verified."
)
PYVERIFY

    # ========================================================
    # 8. COLLECT FINAL TEST METRICS
    # ========================================================

    RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYMETRICS'
import csv
import os
from pathlib import Path

r = Path(os.environ["RUN_DIR"])

arch = (
    "mlp",
    "cnn",
    "lstm",
    "transformer",
    "mlp",
    "cnn",
    "lstm",
    "transformer",
    "mlp",
)

rows = []

for n, a in enumerate(arch, 1):

    client = f"client{n}"

    path = (
        r / "clients" / f"{client}_{a}"
        / f"{client}_pftl_final_metrics.csv"
    )

    with path.open(newline="") as f:
        data = list(csv.DictReader(f))

    if len(data) != 1:
        raise RuntimeError(
            f"Expected one final test row: {path}"
        )

    row = data[0]

    required = (
        "test_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
    )

    for field in required:
        if not row.get(field):
            raise RuntimeError(
                f"Missing {field} in {path}"
            )

    rows.append({
        "method": "PFTL",
        "seed": os.environ["SEED"],
        "group": os.environ["RUN_GROUP"],
        "property_value": os.environ["PROPERTY_VALUE"],
        "client_id": client,
        "architecture": a,
        **row,
    })

columns = list(
    dict.fromkeys(
        key
        for row in rows
        for key in row
    )
)

output = r / "all_clients_final_metrics.csv"
temporary = output.with_suffix(".tmp")

with temporary.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=columns,
    )
    writer.writeheader()
    writer.writerows(rows)

temporary.replace(output)

print(f"Saved {len(rows)} final test rows: {output}")
PYMETRICS

    # Mark successful only after all checks pass.
    touch "$RUN_DIR/PASS"

    echo "PASS: seed=$seed group=$group property=$property"
}

# ============================================================
# 9. RUN ALL EXPERIMENTS
# ============================================================

TOTAL=80
COUNT=0

echo
echo "=================================================="
echo "STARTING PFTL PROPERTY INFERENCE EXPERIMENTS"
echo "Seeds: ${#SEEDS[@]}"
echo "Groups: shadow, heldout"
echo "Properties: 5%, 15%"
echo "Total: $TOTAL"
echo "=================================================="

for seed in "${SEEDS[@]}"; do

    echo
    echo "########## START SEED $seed ##########"

    for group in shadow heldout; do

        for property in 0 1; do

            COUNT=$((COUNT+1))

            echo
            echo "PROGRESS: $COUNT / $TOTAL"

            run_one "$seed" "$group" "$property" || exit 1

        done

    done

    echo "########## COMPLETE SEED $seed ##########"

done

echo
echo "=================================================="
echo "ALL 80 EXPERIMENTS COMPLETED OR SKIPPED AS PASSED"
echo "Results: $ROOT/results/01_mean/gate_on"
echo "=================================================="
SLURM
