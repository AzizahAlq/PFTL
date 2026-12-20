# FedAvg fixed-split 42, matched to Standalone

All six clients use FL_SEED for training randomness and SPLIT_SEED=42 for the stratified train/validation/test partitions. The original FedAvg architecture, gRPC aggregator, training hyperparameters and 8 rounds are unchanged.

Training seeds (30):
32, 123, 12, 999, 308, 5, 77, 45, 101, 190, 17, 42, 88, 202, 314, 512, 2468, 8088, 2026, 4096, 64, 1357, 321, 456, 567, 678, 9099, 1024, 2048, 3141

Run on HPC after placing this folder in the intended directory:

```bash
cd /nfs/aalqahtani/PFTL/phase_one/baselines/fedavg
nohup python -u run_fedavg_30_seeds.py > fedavg_fixed_split_42_launcher.log 2>&1 &
tail -f fedavg_fixed_split_42_launcher.log
```

For a one-seed smoke test, run `python -u run_fedavg_30_seeds.py --seeds 5` first, then run remaining seeds using `--seeds` (do not rerun 5 without clearing its new results). The launcher refuses to overwrite existing seed directories.

Collect results after all runs:

```bash
python collect_fedavg_final_results.py
```

New output is `results_fixed_split_42/`, `fedavg_fixed_split_42_all_30_seeds.csv` and `fedavg_fixed_split_42_collection_issues.csv`. The final metrics already contain tn, fp, fn, tp per client/seed, enabling exact single-class prediction-collapse checks: (tn+fn)==0 or (fp+tp)==0, provided both true classes occur.

IMPORTANT: matching the split seed alone does not guarantee identical records across methods: verify dataset paths, ordering, preprocessing, class labels and split proportions. The supplied FedAvg client2 names CIC-BCCC-NRC-2024, while the Standalone summary names CIC-TabularIoT; investigate before making paired comparisons. The existing FedAvg README states 70/10/20 split, whereas the Standalone client1 log shows 70/10/20.

No end-to-end HPC run was performed here.
