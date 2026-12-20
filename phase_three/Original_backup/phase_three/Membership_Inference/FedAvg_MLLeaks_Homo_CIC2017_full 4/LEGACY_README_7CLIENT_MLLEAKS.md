# FedAvg ML-Leaks — seven-client configuration

All user-editable settings are in `experiment_config.py`. No terminal parameters or exports are needed.

1. Activate your existing Python environment.
2. `python attacks/verify_disjoint_clients.py` (checks source Clients 8 and 9 against all nine CSVs).
3. `python run_fedavg.py` (trains seven clients, writes to separate `results_fedavg_7clients_mlleaks`).
4. `python run_all_adversaries.py` (trains independent shadow Client 8 and transfer Client 9, evaluates three attacks).

Data files are read from the existing `/nfs/aalqahtani/PFTL/datasets/phase_three_datasets/cic2017_clientXX.csv`.
The code in the supplied archive uses **eight classes** (see `CLASS_NAMES`), not ten. This release preserves those eight classes.

The FedAvg Python runner configures the existing modules' per-process settings internally using subprocess environments. No user-entered environment variables or CLI flags are needed. The internal protocol is retained to avoid changing training/aggregation semantics.

Important: source Clients 8 and 9 must not be present in the seven-client FedAvg target run. Existing nine-client results cannot be reused as target models. The overlap checker detects identical complete numeric-feature + class-label rows, but not near-duplicates or shared originating flows. Inspect data provenance before asserting strict independence.

`run_all_adversaries.py` requires a successful seven-client target run with exported probability NPZ. Source models are standalone CNN surrogates, not federated shadow systems. Existing five baseline MIA attacks are retained alongside the three ML-Leaks evaluations.

This archive is code only; no server datasets, trained weights, or completed results are included.
