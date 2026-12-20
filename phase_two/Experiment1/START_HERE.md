# Experiment 1 — recovered full datasets, 61-class global mapping

Six methods: Standalone, FedProto, Static_PFTL, PFTL, FedGH and AlignFed.
Use the companion `Experiment1_Recovered_Mapped_Datasets.zip`, or reconstruct it from the six complete raw CSVs with `prepare_mapped_datasets.py`.

## 1. Install in PFTL_2

Back up the old `phase_two/Experiment1` folder and extract the new `Experiment1` directory under `phase_two/`. Extract the companion mapped-dataset ZIP under `PFTL_2/datasets/`; it creates `phase_two_datasets_recovered/`. The old truncated CSVs are not overwritten.

From this Experiment1 folder, activate your existing TensorFlow 2.16.2 Python environment (the rented Linux GPU already has TensorFlow/CUDA). Run:

```bash
python -m pip install 'grpcio-tools==1.62.3' 'protobuf>=4.25,<5'
bash regenerate_proto.sh
python -m pip check
```

Use `requirements_experiment1.txt` for a new environment; don't reinstall CUDA or the GPU driver. On an existing environment, check the other required packages before installing missing ones. Do not force-upgrade protobuf to version 6.

## 2. Optional reproducible remapping (if you have raw CSVs instead of the companion archive)

Place the SIX original CSVs in a single raw directory. Use a new output directory, not the previous truncated dataset directory:

```bash
python prepare_mapped_datasets.py \
  --raw-dir /path/to/full/raw/csvs \
  --output-dir ../../datasets/phase_two_datasets_recovered
```

The mapper preserves row order and all rows (unknown or missing labels stop the run). It uses the 61-class global dictionary and pre-existing client-local ID orders. It writes original_label, semantic_label, local_label_id and global_label_id, preserves the original columns, audits source/output hashes and class counts, and checks the fixed stratified split. Eleven spelling variants for Client 2 were recovered from the previous mapped CSV's intact source/semantic pairs and cross-checked against the canonical IDs. No global or local IDs were renumbered. Global IDs are checked against the dictionary and excluded from features.

## 3. Bind the recovered data and prepare one immutable split

These environment variables must remain set in the same shell from preparation through training. Use `pwd` to confirm you're in `phase_two/Experiment1`.

```bash
export DATASET_DIR="$(cd ../../datasets/phase_two_datasets_recovered && pwd)"
export SPLIT_DIR="$PWD/splits_recovered_fixed42"
export RESULTS_ROOT="$PWD/results_recovered_fixed42"
python fixed_protocol.py prepare
python fixed_protocol.py verify
```

Use the same environment paths for all six methods and 30 matched training seeds. Do not mix old metrics/splits or synthetic smoke results with this protocol. No model training is performed by the mapping or split validation commands.

## 4. One-round smoke tests

```bash
python run_batch.py FedGH --seed 123 --rounds 1 --tag smoke --execute
python run_batch.py AlignFed --seed 123 --rounds 1 --tag smoke --execute
```

Run sequentially and check that each method completes. For failed runs, inspect the log and choose a fresh smoke tag; never overwrite partial results.

## 5. Full 30-seed runs, 20 rounds

```bash
bash run_local_30_seeds.sh FedGH
bash run_local_30_seeds.sh AlignFed
# Other methods, as needed:
bash run_local_30_seeds.sh Standalone
bash run_local_30_seeds.sh FedProto
bash run_local_30_seeds.sh Static_PFTL
bash run_local_30_seeds.sh PFTL
```

Or use `bash run_local_30_seeds.sh all`. The centralized 30-seed list is in `fixed_protocol.py`, with split seed 42 and 70/15/15 stratified splits. Results are under `$RESULTS_ROOT/matched30/<method>/seed_<seed>/`. Use tmux on the GPU, monitor nvidia-smi, and back up results regularly.

The restored baseline implementations are adaptations of the user's existing archived FedGH and AlignFed code, using a global 61-class label space, local class handling, and shared split/preprocessing. They have not been trained end-to-end in this build environment; run the smoke tests before the 30-seed sweep. No prior results are claimed to be reproduced by these updated runs.
