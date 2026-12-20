#!/bin/bash
#SBATCH --job-name=pftl_prop_eval
#SBATCH --partition=compute
#SBATCH --qos=compute
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=pftl_prop_eval_%j.out
#SBATCH --error=pftl_prop_eval_%j.err
set -euo pipefail
source /nfs/aalqahtani/venv314/bin/activate
cd /nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/PFTL
python evaluate_pftl_property_inference.py --aggregator 01_mean --gate gate_on --client client1 --rounds 5
