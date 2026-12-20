# PFTL Membership Inference (6 seeds)

Uses nine supplied PFTL client scripts, patched with the supplied membership inference recorder, and the **original** `PTFL_Aggregator.py`. Default port **50057** (not 50055/50056). The original client code is preserved under `original_code/`.

Seeds: 64, 123, 256, 321, 456, 567. One clean, gate-on, nine-client federation per seed, 50 rounds.

On HPC:
```bash
cd /nfs/aalqahtani/PFTL/phase_three/Experiment5_PFTL_Membership_Inference
source /nfs/aalqahtani/venv/bin/activate
SEED=64 PORT=50057 bash scripts/run_one.sh
# After validating seed 64, batch:
nohup bash scripts/run_all.sh > logs/all_stages.log 2>&1 < /dev/null &
```

**IMPORTANT:** This package has been statically compiled, but has not been run on your HPC. `PASS` checks nine clients and their MIA JSON/metrics, but the provided aggregator's exact final-round accounting must also be verified from logs. Existing incomplete run directories must be inspected/moved before retrying.

MIA outputs are client-local. A1/full-model attacks may require private-model access and **must not** be presented as server-only attacks. A0 black-box attack also has a distinct threat model. No differential privacy guarantee follows from low observed AUC.

The original patch additionally modifies optional robustness/ETA configuration; compare `code/` with `original_code/` before treating training behavior as identical. This is a six-seed experiment template, not a validated scientific result.
