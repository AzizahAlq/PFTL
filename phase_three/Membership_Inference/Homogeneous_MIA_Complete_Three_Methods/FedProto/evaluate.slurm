#!/bin/bash
#SBATCH --job-name=MIAeval_FedProto
#SBATCH --partition=compute
#SBATCH --qos=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=mia_eval_%j.out
set -Eeuo pipefail
ROOT="/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Complete_Three_Methods/FedProto"
source /nfs/aalqahtani/venv314/bin/activate
python "$ROOT/evaluate.py"
