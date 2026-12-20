#!/bin/bash
#SBATCH --job-name=FedProto_Property
#SBATCH --partition=compute
#SBATCH --qos=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/FedProto/slurm_%j.out
#SBATCH --error=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/FedProto/slurm_%j.err

set -Eeuo pipefail

ROOT=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/FedProto
cd "$ROOT"

source /nfs/aalqahtani/venv314/bin/activate

export PYTHON=/nfs/aalqahtani/venv314/bin/python
export PYTHONPATH="/nfs/aalqahtani${PYTHONPATH:+:$PYTHONPATH}"

# CPU only
export CUDA_VISIBLE_DEVICES=-1

# Limit CPU oversubscription across nine clients
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

# Experiment configuration
export NUM_ROUNDS=50
export SPLIT_SEED=42
export TARGET_CLIENT=2
export AGGREGATOR=mean
export PORT=50054

echo "=========================================="
echo "FedProto Homogeneous Property Inference"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Python: $PYTHON"
echo "Target client: $TARGET_CLIENT"
echo "Rounds: $NUM_ROUNDS"
echo "GPU disabled: $CUDA_VISIBLE_DEVICES"
echo "Started: $(date)"
echo "=========================================="

"$PYTHON" - <<'PY'
import tensorflow as tf
print("TensorFlow:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))
PY

bash "$ROOT/run_all.sh"

echo "=========================================="
echo "FedProto experiment completed"
echo "Finished: $(date)"
echo "=========================================="
