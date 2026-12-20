# FedProto Membership Inference — Experiment 5

Based on uploaded FedProto source; PFTL-style folder structure. This package has **not** been run on the HPC.

## Layout
- `code/`: FedProto aggregator and nine clients, patched to run final MIA
- `original_code/`: unmodified supplied Python source
- `scripts/`: launcher, validation and results summary
- `results/seed_<SEED>/client1..client9`: client metrics and `clientN_mia.json`, `clientN_mia_metrics.csv`
- `results/seed_<SEED>/server`: aggregator outputs
- `results/seed_<SEED>/server.log` and `clientN.log`: execution logs
- `results/summary.csv`: combined MIA results
- `logs/all_seeds.log`: batch log

## HPC
```bash
cd /nfs/aalqahtani/PFTL/phase_three/Experiment5_Fedproto_Membership_Inference
source /nfs/aalqahtani/venv/bin/activate
SEED=64 PORT=50058 bash scripts/run_one.sh
nohup bash scripts/run_all.sh > logs/all_seeds.log 2>&1 < /dev/null &
```

Defaults: nine clients, 50 rounds, six seeds (64, 123, 256, 321, 456, 567), TON-IoT virtual-client CSVs. Requires TensorFlow, gRPC, NumPy, scikit-learn, and the original FedProto dependencies.

## MIA interpretation
A0 is prediction-loss black-box MIA with class-matched training vs test samples. A1 local/global prototype distance uses private embeddings and is **privileged client-side diagnostic**, not a server-only prototype attack. A1 shared-gradient and full-gradient attacks from PFTL have **not** been reproduced, because FedProto exchanges prototypes rather than weights. Do not claim attack parity. Validation checks output files but cannot certify full 50-round completion; inspect server logs. Check that train and test sets are disjoint by original record IDs before publishing results.
