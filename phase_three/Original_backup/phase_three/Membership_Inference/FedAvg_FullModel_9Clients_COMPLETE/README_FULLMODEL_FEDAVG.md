# Full-model synchronous FedAvg — nine CIC-IDS-2017 clients

This corrected package uses `fedavg_base/code/fedavg_client_CNN.py` and
`fedavg_base/code/fedavg_full_model_server.py`. Neither imports PFTL.
The original PFTL code is archived under `legacy_pftl_reference/` and is NOT executed.

## Training
Run from the project root:
```bash
python run_fedavg.py
```
The launcher checks all nine CSVs, starts a server and nine clients, and saves
30 rounds of complete client model weights (18 tensors per update).
Output is `fedavg_base/results_fullmodel_fedavg_9clients_fedmia_ready/seed_64/`.

## Verification
```bash
python fedavg_base/scripts/verify_fullmodel.py fedavg_base/results_fullmodel_fedavg_9clients_fedmia_ready/seed_64 30
```

## Scientific notes
* Model: Conv1D(32)-BN-pool-dropout-Conv1D(64)-BN-GAP-Dense(8)-Dense(8)-Dense(8 logits).
* All clients must have the same number/order of input features and eight-class mapping.
* Split is 70/15/15; default split seed equals training seed. Data scaler is fitted to local train only.
* The server forms a common initial model by sample-weighted averaging all nine initial CNNs.
* Each round: broadcast global full weights, train locally, upload all weights, weighted FedAvg.
* This code captures full-model weights for subsequent FedMIA analysis. FedMIA-I and FedMIA-II are NOT implemented.
* Full-model capture can expose sensitive information. Restrict access to results.
* No runtime training was performed in this environment; test first on the HPC node.
