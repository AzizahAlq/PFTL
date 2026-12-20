# Fedavg_Homogeneous_Property_Inference

Adapted from the uploaded FedAvg_Property_Inference_TONIoT_10Clients_Clean implementation.

## Configuration
- CIC-IDS-2017: `/nfs/aalqahtani/PFTL/datasets/phase_three_datasets/cic2017_client01.csv` through `cic2017_client09.csv` (all must exist).
- 9 homogeneous Conv1D CNN clients, full-model synchronous FedAvg (mean).
- Eight aligned classes in this order: BENIGN, DoS Hulk, DDoS, PortScan, DoS GoldenEye, FTP-Patator, DoS slowloris, DoS Slowhttptest. DDoS is index 2.
- PIA target client1, DDoS prevalence 5% vs 15%, 2,000 training records per condition.
- Shadow and held-out training-record pools are disjoint, but seeds within each pool may reuse records.
- Training seeds: 64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141 (first ten from the prior PIA seed list).
- Fixed split seed 42, 30 rounds, port 50168 (check port availability).

## Before running
The dataset files are on your university server and were not available here for testing. Run `python prepare_dataset.py` and verify nine clients, the class mapping, and enough records for each property pool. Client1 must have at least 300 DDoS and 1,900 non-DDoS records in EACH half of its training split. The code will raise an error if insufficient. Other clients retain their original training data.

## Commands
```bash
source ~/venv/bin/activate
cd /nfs/aalqahtani/PFTL/phase_three/Property_Inference/Fedavg_Homogeneous_Property_Inference
python prepare_dataset.py
# Smoke test: four runs (one seed x two properties x shadow/heldout)
SPLIT_SEED=42 python run_property_experiments.py --seeds 64
python evaluate_property_inference.py
# Full run (skips PASS-completed runs)
SPLIT_SEED=42 bash run_all.sh
```
`run_all.sh` evaluates the PIA after all runs finish. It launches 40 FL runs (10 seeds x 2 prevalence levels x 2 record pools). Results live in `fedavg_base/property_runs` and `property_analysis`.

Note: this is adapted source code with syntax validation only, not a verified end-to-end execution on the server.

## Nine independent FedAvg client entrypoints
`fedavg_base/code/fedavg_client1_CNN.py` through `fedavg_client9_CNN.py` are separate entrypoints. The launcher starts all nine as independent Python processes. They share `fedavg_client_CNN.py` implementation and use identical PFTL-aligned CNN backbones: Conv1D(32), BN, MaxPool, Dropout(.25), Conv1D(64), BN, GAP, Dense(8) adapter, Dense(8) shared, eight logits. FedAvg still exchanges full model weights, not PFTL shared-only weights. Default launcher port 50168. Syntax checked; not tested on university data.
