# Client 2 property inference repair

## Verified defects in uploaded source

1. Both active SLURM runners omitted `PRIVACY_EVAL=1`. The server therefore never wrote `server/privacy_client_updates/*.npz`, and Client 2 never called `apply_privacy_property` (its property manipulation is guarded by the same flag). **Prior runs without this flag cannot be interpreted as property_05/property_15 experiments.**
2. `run_client2.slurm` placed property 0 and property 1 in the same `property_05` directory; property 1 could be skipped when property 0 had PASS.
3. Both runners wrote PASS after client exit without checking the required updates.
4. The older `run_client2_v1.slurm` references `scripts/run_one.sh`, which was not included in the uploaded ZIP. It now exits with an explanation instead of attempting to run.

## Changes

- Enabled `PRIVACY_EVAL=1` in active runners.
- Fixed separate `property_05` and `property_15` directories in the combined runner.
- Added `scripts/validate_client2_capture.py` to verify each Client 2 NPZ, all expected rounds, aggregation log, and target property manifest before PASS or SKIP.
- Moved server capture before accumulation/acceptance, so a failed save rejects the update rather than silently accepting it; logged rejected update errors.
- Preserved the existing model, attack feature extractor, and evaluation methodology.

## Usage

Back up your existing HPC folder. **Do not overwrite historical results.** Copy the corrected `code/`, `scripts/`, and evaluator into a separate experiment directory and update the `ROOT` paths in SLURM runners and `--root` evaluator argument accordingly. For the default HPC location in these scripts, archive/rename old `results` and `property_analysis` first, or use a separate root. Do not execute two experiments using the same port.

The combined runner is `scripts/run_client2.slurm` (40 configurations: two property values, two groups, ten seeds). The `scripts/run_client2_v2.slurm` runner executes only property 15 (20 configurations); do not run both on the same outputs. Submit from the compute scheduler with `sbatch scripts/run_client2.slurm` after updating the root. The runners currently request a GPU but explicitly disable GPU usage (`CUDA_VISIBLE_DEVICES=-1`), so request an appropriate CPU allocation instead if your cluster supports it.

Evaluate after full runs:

```
python evaluate_pftl_property_inference.py --root /path/to/fixed/experiment --client client2 --label 2 --aggregator 01_mean --gate gate_on
```

## Research interpretation

The attack uses individual pre-aggregation updates from Client 2. Global checkpoints are not equivalent. Shadow and heldout groups are constructed from disjoint training-index pools, but runs within each group reuse those pools across seeds; do not claim independent records across seeds. Validate label-2 availability and manifest counts before running all seeds. The evaluator currently checks a fixed `(8,8)` kernel and `(8,)` bias; verify the actual shared layer shape on the first successful run.

## Validation status

Python syntax compilation and shell syntax checks passed. No live training, SLURM, TensorFlow, or dataset execution was possible in this environment. Start with one fresh short smoke test in a distinct results directory, inspect manifest and NPZ, then run the full 50-round experiment.
