# Experiment 4 — revised balanced 1,000 per local class

The original five 3,300-row client files were incomplete on the Mac. This is a new, distinct reconstruction using the verified 200,000-row CIC-IDS-2017 raw source, which has 1,031 rows of DoS GoldenEye. The five clients retain the same labels and architectures; each uses 1,000 records per label (3,000 per client; 15,000 overall), no replacement, and all 15,000 selected source record IDs are distinct. Sampling seed 42; stratified 70/15/15 split seed 42, yielding 2,100/450/450 per client (700/150/150 per class). The original source contains no duplicate feature rows. No original 1,100-per-class results should be mixed with this revised experiment; update manuscript counts and provenance.

## Install and prepare

Back up the old Experiment4 directory, then extract this new Experiment4 folder beneath `PFTL_2/phase_two/`. From the new folder, activate the existing TensorFlow environment and run:

```bash
unset DATASET_DIR SPLIT_DIR RESULTS_ROOT
python prepare_disjoint_datasets.py \
  --source ../../datasets/phase_two_datasets/Experment1/D4_Merged_ALL_CIC_IDS_2017_TOTAL_200K.csv \
  --output-dir ../../datasets/phase_two_datasets/DISJOINT_ATTACK-LABEL_dataset_1000
```

Alternatively, extract the companion revised dataset archive under `PFTL_2/datasets/phase_two_datasets/`. It contains the same generated five CSVs and construction audit. Use either the archive OR the builder, not both in the same target directory. Neither overwrites the old client files.

```bash
bash regenerate_proto.sh
python fixed_protocol.py check-data
python fixed_protocol.py prepare && python fixed_protocol.py verify
# Local test only (one seed and one epoch/round):
caffeinate -i env ALLOW_CPU_SMOKE=1 python run_batch.py all --seed 123 --rounds 1 --tag local_smoke_all --execute --resume
```

The local CPU exception applies only to one-round runs. For GPU, do not set `ALLOW_CPU_SMOKE`. Full study: 30 training seeds, 50 communication rounds/epochs, five methods, five clients. The GPU environment must have TensorFlow CUDA, compatible protobuf and the dependencies in requirements_experiment4.txt.

```bash
unset ALLOW_CPU_SMOKE
bash run_local_30_seeds.sh all
```

Default split and result directories: `splits_revised1000_fixed42` and `results_revised1000`. Server/client count checks, result validation and tests have been updated from 3,300 to 3,000. This package is not yet end-to-end trained. The source-row metadata are excluded from model predictors. The added FedGH and AlignFed baselines retain the prior adaptations and local valid-class masking.
