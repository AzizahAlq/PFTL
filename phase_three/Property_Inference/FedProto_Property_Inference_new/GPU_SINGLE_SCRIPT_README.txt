FedProto: one SLURM launcher only: scripts/run_fedproto.slurm
GPU-only, 20 sequential seeds, 4 property runs per seed, 9 simultaneous clients per run.
All nine clients have a configurable TF_CLIENT_GPU_MB=2200 MiB GPU allocation cap.
One 24 GiB GPU may still be insufficient for some architectures; check errors.
The code and server/clients use the original per-run output validation and logging.
IMPORTANT: Original Python code uses package-qualified imports; ensure PYTHONPATH/package layout matches the HPC environment.
Existing incomplete run directories are preserved and stop the launcher.
48h job limit may not suffice for 80 runs; rerun to skip PASS runs.
Before using: verify target datasets, import paths, output paths, and GPU memory requirements.
Submit: sbatch scripts/run_fedproto.slurm
