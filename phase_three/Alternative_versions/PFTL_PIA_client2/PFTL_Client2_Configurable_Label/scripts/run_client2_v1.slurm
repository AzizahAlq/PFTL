#!/bin/bash
#SBATCH --job-name=PFTL_C2_GPU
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
echo "Deprecated launcher: scripts/run_one.sh is not included. Use run_client2.slurm or run_client2_v2.slurm." >&2
exit 2

ROOT="/nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Client2_Configurable_Label"
VENV="/nfs/aalqahtani/venv"

unset PYTHONHOME PYTHONPATH
source "$VENV/bin/activate"
export PATH="$VENV/bin:$PATH"
export PYTHON="$VENV/bin/python"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TARGET_CLIENT=client2
export TARGET_LABEL=2
export NUM_ROUNDS=50
export PORT=50061
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1

SEEDS=(64 256 321 456 567 678 789 1024 2048 3141)

cd "$ROOT"
echo "Job: ${SLURM_JOB_ID:-unknown} Node: $(hostname)"
echo "Python: $PYTHON"
"$PYTHON" - <<'PY'
import sys, numpy, tensorflow, pandas, sklearn, grpc
print('Python:', sys.executable)
print('NumPy:', numpy.__version__)
print('TensorFlow:', tensorflow.__version__)
print('Pandas:', pandas.__version__)
print('Scikit-learn:', sklearn.__version__)
print('gRPC:', grpc.__version__)
PY

# Use run_one.sh directly so no other launcher can override PYTHON.
# It skips PASS runs and refuses to overwrite incomplete directories.
failed=0
for stage in 1 2 3 4 5 6; do
  case "$stage" in
    1) method=mean;         gate=1 ;;
    2) method=mean;         gate=0 ;;
    3) method=median;       gate=1 ;;
    4) method=median;       gate=0 ;;
    5) method=trimmed_mean; gate=1 ;;
    6) method=trimmed_mean; gate=0 ;;
  esac
  echo "===== Stage $stage: $method gate=$gate ====="
  for seed in "${SEEDS[@]}"; do
    for group in shadow heldout; do
      for property in 0 1; do
        echo "Stage=$stage seed=$seed group=$group property=$property"
        if SEED="$seed" RUN_GROUP="$group" PROPERTY_VALUE="$property" \
           AGG_METHOD="$method" GATE_ENABLED="$gate" \
           PYTHON="$PYTHON" bash "$ROOT/scripts/run_one.sh"; then
          echo "OK: stage=$stage seed=$seed group=$group property=$property"
        else
          echo "FAILED: stage=$stage seed=$seed group=$group property=$property" >&2
          failed=$((failed+1))
          echo "Stopping to avoid repeated failures; existing outputs preserved." >&2
          exit 1
        fi
      done
    done
  done
done

echo 'All 240 run configurations completed or previously passed.'
