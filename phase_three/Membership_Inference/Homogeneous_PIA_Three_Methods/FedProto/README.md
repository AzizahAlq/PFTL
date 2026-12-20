# FedProto Homogeneous Property Inference — Nine Separate Clients

Each client has its own executable `fedproto_client1_CNN.py` through `fedproto_client9_CNN.py` and runs in an independent Python process. A separate gRPC server on port 50054 aggregates 8-dimensional class prototypes (not model weights). `fedproto_client_CNN.py` contains shared implementation, while each named entrypoint sets a fixed client identity.

The CNN backbone matches the PFTL reference: Conv1D(32) -> BN -> MaxPool -> Dropout(.25) -> Conv1D(64) -> BN -> GAP -> Dense(8) adapter -> Dense(8) representation -> 8 logits. PFTL shares its Dense(8) weights, FedAvg aggregates all model weights, FedProto exchanges per-class representation prototypes.

CIC-IDS-2017: nine clients, eight aligned labels; client1 DDoS property 5% vs 15% of 2,000 train records; clean 70/15/15 splits, split seed 42, disjoint shadow and heldout training pools, ten seeds, thirty rounds. Each run launches nine independent clients plus the server. Other clients use full training splits.

Run one smoke test: `SEED=64 RUN_GROUP=shadow PROPERTY_VALUE=0 NUM_ROUNDS=1 bash scripts/run_one.sh`
Run full: `PORT=50054 SPLIT_SEED=42 bash run_all.sh`
Each run has its own `process_logs/client1.log` through `client9.log`, `server.log`, per-client metrics, server prototype captures, and a PASS marker.

Privacy caveat: FedProto class counts are transmitted to the server; 5% vs 15% prevalence is directly observable through counts. High attack AUC may reflect disclosed counts rather than prototype information. The attacker evaluation includes counts; report this explicitly.

Validation: Python syntax compilation performed; training on university datasets has not been run in this environment. `run_all.sh` evaluates the attack only after all configurations complete.
