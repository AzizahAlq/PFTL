#!/usr/bin/env bash
#SBATCH --job-name=exp1_fixed42
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --array=0-29%1
#SBATCH --output=slurm-%x-%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the Experiment1 directory}"
METHOD="${1:-PFTL}"
if [[ -n "${VENV:-}" ]]; then source "$VENV/bin/activate"; fi
export TF_FORCE_GPU_ALLOW_GROWTH=true
exec "${PYTHON:-python}" run_batch.py "$METHOD" --seed-index "$SLURM_ARRAY_TASK_ID" --execute --resume --timeout 82800
