# FedAvg Homogeneous Label Flipping — corrected standalone package

This version uses the bundled standalone `common.py` training implementation.
It fixes the previous broken launcher (which referenced missing files), and removes
the obsolete PFTL client/MIA recorder dependency. It uses full-model FedAvg aggregation,
not shared-layer aggregation or a PFTL gate.

Requirements: Python with numpy, pandas, scikit-learn, tensorflow.
Nine CSVs: cic2017_client01.csv ... cic2017_client09.csv in DATA_DIR.
Training-only cyclic label flipping on clients 1..malicious_count.
Fixed stratified 70/15/15 splits using SPLIT_SEED=42. StandardScaler fit on training.
All 10 training seeds, 3 aggregation rules, 4 attack levels, 50 rounds.
Mean is sample-count weighted; median and 20%-trimmed mean are coordinate-wise.

Smoke test:
SPLIT_SEED=42 SEEDS=64 AGG_METHODS=mean LEVELS=0 ROUNDS=1 bash run_all.sh

Full:
SPLIT_SEED=42 bash run_all.sh

Logs: results/<aggregator>/attack_<n>of9/seed_<seed>/run.log
Metrics: client_final_metrics.csv; split_audit.json; round_log.csv.
No gRPC or ports: the nine clients are simulated sequentially within one process.
This is a change in execution architecture from the previously uploaded gRPC
client/server implementation; validate equivalence before using for publication.
This has passed syntax checks, not runtime training against server datasets.
