# FedAvg homogeneous MIA - corrected package

Root on cluster: `/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Complete_Three_Methods/FedAvg`

Fixes: restored run_one.sh, absolute SLURM root, sequential job array (%1), local Python imports, 9-client aggregation, task-specific port, 50-round client validation, evaluate.slurm root. Initialization round -1 is retained.

IMPORTANT: This ZIP contains only FedAvg. It does not include FedProto or PFTL.

Stop existing jobs and back up the existing FedAvg directory before copying these files into it. Do not overwrite the existing results directory.

Single-seed test: `sbatch --array=0 run_mia.slurm`

Only after successful test: `sbatch --array=1-9%1 run_mia.slurm`

Existing STARTED markers intentionally block accidental overwrite; archive incomplete seed directories first.

Validation: syntax and Python compilation checked locally; full training not executed here.
