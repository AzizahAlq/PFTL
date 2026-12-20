# FedProto homogeneous CNN label-flipping package

Based on the user's uploaded `fedavg_identical.zip` and, for FedProto,
`fedproto_lp_codes 2.zip`. Dataset files are NOT included.

Dataset directory:
`/nfs/aalqahtani/PFTL/datasets/phase_three_datasets/`
Client files: `cic2017_client01.csv` ... `cic2017_client09.csv`.

- All nine clients use a CNN.
- SPLIT_SEED=42 fixes stratified 70/15/15 partitions across methods.
- Training seeds: 64 256 321 456 567 678 789 1024 2048 3141
- Aggregators: mean, median, trimmed_mean.
- Malicious clients: first 0, 1, 2, or 3 clients.
- Label flip: cyclic class ID shift on training labels only, default rate 1.0.
- 50 rounds. No validation gate.
- Mean: original count-weighted class-prototype mean.
- Median: coordinate-wise.
- Trimmed mean: 20% coordinate-wise per class; trim floor(0.2*n) each side.

## Preflight
`python verify_shared_splits.py --data-dir /nfs/aalqahtani/PFTL/datasets/phase_three_datasets --split-seed 42 --out results/split_manifest.json`

Compare `results/split_manifest.json` across all three methods.
Identical hashes verify split membership on the same raw datasets.

## Smoke test (recommended before full experiment)
`SEEDS=64 AGG_METHODS=mean LEVELS=0 ROUNDS=1 bash run_all.sh`

## Full experiment
`SPLIT_SEED=42 bash run_all.sh`

Default port: 50063.
Override PORT if occupied. Run each method in a separate tmux session.
Output under results/<aggregator>/attack_<N>of9/seed_<seed>.

## Limitations
The packages have been syntax-checked, but not executed against the
server-side CSVs or TensorFlow/gRPC runtime. Do not launch all 120
configurations until the smoke test finishes and client/server logs
confirm correct final metrics. The FedProto code was adapted from a
different 10-class experiment to the CIC-IDS-2017 8-class label space;
its model/prototype behavior needs runtime verification. The original
PFTL/FedAvg client includes optional privacy-related modules, but
the launcher disables MIA and update attacks. 
