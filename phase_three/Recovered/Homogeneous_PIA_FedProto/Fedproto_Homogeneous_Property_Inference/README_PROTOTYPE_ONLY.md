# FedProto prototype-only property inference

The original evaluate_property_inference.py is **count-aware**. The new evaluate_prototype_only.py reads **only** proto_0...proto_7 (8-dimensional vectors), never count_* fields. If any class prototype is missing, that run is excluded rather than revealing class absence through a missing-value indicator.

## Existing Client 1 DDoS observations
```bash
python evaluate_prototype_only.py --target-client 1 --target-label 2
```
Outputs are written to property_analysis/prototype_only/client1/label_2/. No training is required if the saved runs include complete prototype observations.

## New Client 2 / configurable label training
`run_property_experiments.py` and `fedproto_client_CNN.py` now accept `--target-label` / TARGET_LABEL (0...7); default remains DDoS=2. Client2 results are saved separately under property_runs/client2/. Non-DDoS label runs are separated under property_runs/client2/label_N/.
```bash
# On a SLURM compute node, not the login node:
python run_property_experiments.py --target-client 2 --target-label 2 --rounds 50
python evaluate_prototype_only.py --target-client 2 --target-label 2
```
Change `--target-label 2` to another ID only if enough records exist in both disjoint pools.

Class mapping: 0 BENIGN, 1 DoS Hulk, 2 DDoS, 3 PortScan, 4 DoS GoldenEye, 5 FTP-Patator, 6 DoS slowloris, 7 DoS Slowhttptest.

Important: count-free **attack features** do not make the FedProto communication protocol count-free. The server still receives counts and the original count-aware direct-disclosure result remains relevant. Existing runs reuse record pools across seeds; confidence intervals are conditional on the trained attacker and do not establish independent-record uncertainty. The code was syntax-checked but not run on HPC datasets.
