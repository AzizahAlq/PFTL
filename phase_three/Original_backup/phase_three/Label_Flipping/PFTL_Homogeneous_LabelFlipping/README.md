# PFTL Homogeneous Label Flipping

Uses the original distributed PFTL client/server architecture and validation gate.

Matches FedAvg's attack: nine clients; eight CIC-IDS-2017 classes; malicious clients 1..N for N=0,1,2,3; 100% cyclic label flip (y+1)%8 on training labels only; clean validation and test sets. Ten seeds, split seed 42, 50 rounds, mean/median/trimmed_mean.

No membership inference or shadow-model code.

Smoke test:
SEEDS="64" AGG_METHODS="mean" LEVELS="0" SPLIT_SEED=42 bash run_all.sh

Full:
SPLIT_SEED=42 bash run_all.sh

Output:
results/<aggregator>/attack_<N>of9/seed_<seed>/client_final_metrics.csv

Each complete run must have nine final client records. Check matching dataset files and split manifests before direct cross-method comparison. Code syntax was checked, but no full federated run was executed here.
