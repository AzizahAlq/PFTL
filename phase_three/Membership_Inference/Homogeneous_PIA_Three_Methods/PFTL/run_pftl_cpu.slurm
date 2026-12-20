#!/bin/bash
#SBATCH --job-name=PFTL_Property
#SBATCH --partition=compute
#SBATCH --qos=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/PFTL/slurm_%j.out
#SBATCH --error=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/PFTL/slurm_%j.err

set -Eeuo pipefail

# ==========================================
# Directories and Python environment
# ==========================================
ROOT=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/PFTL

cd "$ROOT"

source /nfs/aalqahtani/venv314/bin/activate

export PYTHON=/nfs/aalqahtani/venv314/bin/python
export PYTHONPATH="/nfs/aalqahtani${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

# ==========================================
# CPU configuration
# ==========================================
export CUDA_VISIBLE_DEVICES=-1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

# ==========================================
# Property inference configuration
# ==========================================

# Same 10 seeds as FedProto
export SEEDS="64 256 321 456 567 678 789 1024 2048 3141"

# 50 federated rounds
export NUM_ROUNDS=50

# Fixed data split
export DATA_SPLIT_SEED=42

# PFTL server port
export PORT=50061

# Stage 1 = Mean aggregation + Gate ON
STAGE=1

echo "=========================================="
echo "PFTL Homogeneous Property Inference"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $PYTHON"
echo "TensorFlow execution: CPU only"
echo "Target client: Client 1"
echo "Aggregation: Mean"
echo "Gate: ON"
echo "Rounds: $NUM_ROUNDS"
echo "Split seed: $DATA_SPLIT_SEED"
echo "Seeds: $SEEDS"
echo "Stage: $STAGE"
echo "Started: $(date)"
echo "=========================================="

# ==========================================
# Verify TensorFlow environment
# ==========================================
"$PYTHON" - <<'PY'
import sys
import numpy as np
import tensorflow as tf

print("Python:", sys.version)
print("NumPy:", np.__version__)
print("TensorFlow:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))
PY

# ==========================================
# Run PFTL Mean + Gate ON
# ==========================================

bash "$ROOT/scripts/run_stage.sh" "$STAGE"

echo "=========================================="
echo "PFTL PROPERTY INFERENCE COMPLETED"
echo "All 10 seeds finished successfully"
echo "Aggregation: Mean"
echo "Gate: ON"
echo "Finished: $(date)"
echo "=========================================="
