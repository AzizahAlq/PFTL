Standalone Phase One — CLEANED dataset revision

Dataset paths: /nfs/aalqahtani/PFTL/datasets/phase_one_datasets/cleaned/clientN...csv
Split: 70% train, 15% validation, 15% test, stratified; SPLIT_SEED=42.
Training seeds, architectures, optimizer, batch sizes, epochs, metrics and memory logging retained.
Client 2 excludes metadata (Flow ID, Src/Dst IP and ports, Timestamp) and Label from model inputs.
Result directory is isolated: results_cleaned_70_15_15_split42.

On HPC, copy contents of standalone/ into /nfs/aalqahtani/PFTL/phase_one/baselines/standalone_phase1/ (or edit BASE in the shell launcher).
Run from the standalone directory:
  SEED=32 SPLIT_SEED=42 python client1_Standalone.py
  CLIENTS='1' SEEDS='32' bash run_standalone_30seeds.sh
  bash run_standalone_30seeds.sh

WARNING: Test data files are not included in this archive. Confirm paths exist.
WARNING: Re-run all compared methods using exactly the same cleaned datasets, row order, feature exclusion and splits.
WARNING: For Client 4 and Client 5, categorical strings coerced to zero by existing code can destroy signal. Inspect actual cleaned CSV dtypes and encoding before publication.
WARNING: No HPC execution or dataset-content verification performed here.
