#!/bin/bash
#SBATCH --job-name=MIA_FedProto
#SBATCH --partition=compute
#SBATCH --qos=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-9%1
#SBATCH --output=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Complete_Three_Methods/FedProto/slurm_%A_%a.out
#SBATCH --error=/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Complete_Three_Methods/FedProto/slurm_%A_%a.err
set -Eeuo pipefail
ROOT="/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Complete_Three_Methods/FedProto"
source /nfs/aalqahtani/venv314/bin/activate
export CUDA_VISIBLE_DEVICES=-1
export TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1
SEEDS=(64 256 321 456 567 678 789 1024 2048 3141)
export SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
export NUM_ROUNDS=50
export SPLIT_SEED=42 DATA_SPLIT_SEED=42
export MIA_ENABLED=1 PIA_ENABLED=0 PRIVACY_EVAL=0
export DATA_DIR="${DATA_DIR:-/nfs/aalqahtani/PFTL/datasets/phase_three_datasets}"
export PYTHONPATH="$ROOT/code:${PYTHONPATH:-}"
cd "$ROOT"
bash "$ROOT/run_one.sh" "$SEED"
