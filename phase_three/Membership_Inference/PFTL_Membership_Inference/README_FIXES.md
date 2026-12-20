# PFTL MIA corrected code bundle

## Identified defect
The supplied archive omitted `code/fl_attacks.py`, yet all nine client scripts import it. This causes a shared `ModuleNotFoundError` on clean starts. Added a compatibility implementation. Non-clean update poisoning is intentionally unsupported by this MIA-only helper.

## Logging
`mia_shared_layer.py` now checkpoints both clientN_mia.json and clientN_mia_metrics.csv after each completed attack, and logs progress every 100 gradient records. Existing per-client status files remain in place. `verify_mia.py` checks all 45 attacks before PASS.

## Methodological warning
The supplied MIA implementation is reconstructed and has identical A1_shared_loss_delta and A1full_loss_delta scores. It is NOT validated as scientifically equivalent to historical experiments. Do not claim these as independent attacks or combine with historical AUCs without methodological review. The full-model gradient attack may remain slow (4000 examples per client at default n_per_side=2000).

## Before running on HPC
1. Stop any running MIA processes. Back up old `code/`, `scripts/`, and `results/`.
2. Copy this folder into a separate experiment directory; do not overwrite active results.
3. Activate the correct TensorFlow environment. Check imports with `cd code && python -c "import tensorflow,grpc,sklearn,pandas; import fl_attacks,mia_shared_layer; print('imports OK')"`.
4. Test one client with a small smoke-test seed and a separate output directory before starting the nine-client batch.
5. The launcher refuses to overwrite an existing seed directory. Move it aside explicitly only after backing it up.
6. No end-to-end HPC training run was performed here; local checks are syntax and static interface checks only.
