# Nine-client homogeneous CNN MIA — three independent methods

This bundle includes separate **FedAvg**, **FedProto**, and **PFTL** code folders, each with `run_mia.slurm`, `run_one.sh`, `evaluate.slurm`, `evaluate.py`, and local `mia_core.py`. Each training run exports actual train (member) and test (nonmember) predictions after the final federated round. A0 computes true-label negative loss scores and class-matches membership samples. FedProto's `common.py` dependency is eliminated by inlining its original CNN, class mapping, seeding and evaluation functions. Property inference is explicitly disabled. Existing property-inference outputs are not touched.

## Install on HPC

Extract `Homogeneous_MIA_Complete_Three_Methods.zip` into `/nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/` (or elsewhere). Run each method independently:

```bash
cd /nfs/aalqahtani/PFTL/phase_three/Membership_Inference/Homogeneous_MIA_Three_Methods/Homogeneous_MIA_Complete_Three_Methods/FedAvg
sbatch run_mia.slurm
# Repeat in FedProto and PFTL
```

`run_mia.slurm` is a 10-task SLURM array (one seed per task, at most two simultaneous); each task starts a server and nine clients on the same compute node, trains for 50 rounds and writes to `results/seed_N/clientM/mia_predictions.npz`. It refuses to overwrite a run containing STARTED; inspect failed runs and move or remove that new MIA-only seed folder before rerunning. Once all 10 seeds are PASS, submit `sbatch evaluate.slurm` in each method folder. Output: `analysis/mia_all_seeds.csv`, `analysis/mia_summary.csv`, `analysis/missing_or_invalid.txt`.

## Important limitations

* This is **A0 final-model loss MIA**, not a FedMIA gradient-attack implementation. Communication-based attacks and prototype-distance A1 require separate, threat-model-specific evaluation and are not included.
* The exported records are training-vs-test split positions, with a fixed split seed 42. This guarantees position disjointness *within a client*, not necessarily unique content across duplicates or across clients. Check row IDs/hashes before claiming record-level disjointness.
* FedAvg's label mapping is pinned to the eight-class order in the supplied FedProto/PFTL source. Verify the dataset manifest and labels match before running.
* The reference PFTL client has its own data and model implementation; its existing behavior is otherwise preserved. Do not run this beside other jobs using the same fixed localhost ports on the same node.
* FedAvg/FedProto source originally imported external project paths. FedAvg `prepare_dataset.get_labels` was replaced with a strict `Attack` column label reader. FedProto's original privacy-property function is still imported but is not called because PIA_ENABLED=0; see below for import portability.
* This code has been syntax-checked, **not** end-to-end validated on the HPC. Inspect initial logs and test one seed before submitting all arrays.
