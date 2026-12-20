# FedProto Experiment 5 — Label-Flipping Batch Runner

Uses the corrected fixed-size, without-replacement label-flipping selection in all nine clients.

## Run on KFUPM HPC login/allocated compute node

```bash
cd fedproto_LF
source /path/to/your/venv/bin/activate
chmod +x run_all_seeds.sh
DATA_DIR=/nfs/aalqahtani/PFTL/datasets/phase_two_datasets/ton_iot_10_virtual_clients \
nohup bash run_all_seeds.sh > launcher.log 2>&1 &
```

The script executes **40 federated runs**: ten seeds × malicious counts 0, 1, 2, 3.
Each run launches one aggregator and nine clients, with 50 rounds by default.
Client identities C1, C1–C3 are malicious for levels 1–3 respectively.
Default flip rate is 1.0 (all malicious-client training labels).

## Configuration

Environment variables: `PYTHON`, `DATA_DIR`, `RESULTS_DIR`, `SEEDS` (space-separated), `ROUNDS`,
`FLIP_RATE`, `PORT`, `MAX_RUN_SECONDS`, `SERVER_START_SECONDS`, `RETRY_FAILED`.

Smoke test first:
```bash
SEEDS="64" ROUNDS=2 MAX_RUN_SECONDS=1200 bash run_all_seeds.sh
```
This executes four attack levels. Use a separate `RESULTS_DIR` for smoke tests.
Do not mix smoke-test outputs with full experiments.

## Results

`results/malicious_0/seed_64/server/server.log` and
`results/malicious_0/seed_64/client1/client.log` through `client9/client.log`.
Each client also saves final test metrics, confusion matrices, and convergence logs.
A run receives `COMPLETE` only after all clients exit successfully and the validator
finds 50 server aggregation rounds, nine participating clients each round, and expected outputs.

The launcher refuses to overwrite existing incomplete runs unless `RETRY_FAILED=1`.
When retrying, it moves the previous run directory to a timestamped backup.
`validation_summary.csv` summarizes validation outcomes.

## Important fairness caveat

Identical random sampling code **does not prove** identical poisoned record IDs
across FedProto and PFTL. Audit source dataset hashes, train/test split IDs, and
poisoned record IDs separately before making a matched-attack claim.
