# Client 2 / configurable target-label property inference

This is a separate copy of the provided homogeneous PFTL experiment, modified to allow `TARGET_CLIENT` and `TARGET_LABEL` for all nine client programs. Original results are not included and the existing experiment directory is not changed.

Labels: 0 BENIGN, 1 DoS Hulk, 2 DDoS, 3 PortScan, 4 DoS GoldenEye, 5 FTP-Patator, 6 DoS slowloris, 7 DoS Slowhttptest.

**Preflight:** Confirm that the target client's training partition has at least 600 selected-class examples and 3800 non-selected-class examples (300 + 300 and 1900 + 1900 across disjoint shadow/heldout pools). Actual pool splitting and train/validation splitting can impose additional constraints. `privacy_property.py` raises a clear error when insufficient. Label 0 is technically supported but changes the question to benign prevalence.

**SLURM:** Run via an allocated compute node, not on the HPC login node. Use a unique port per concurrent job. The 9 client processes can use substantial resources; size requests based on measured memory/CPU.

Example smoke test in a separate working copy, using an available compute-node allocation:

```bash
cd /nfs/aalqahtani/PFTL/phase_three/Property_Inference/PFTL_Client2_Configurable_Label
source ~/venv/bin/activate
python -m py_compile code/*.py evaluate_pftl_property_inference.py
SEED=64 RUN_GROUP=shadow PROPERTY_VALUE=0 AGG_METHOD=mean GATE_ENABLED=1 TARGET_CLIENT=client2 TARGET_LABEL=2 NUM_ROUNDS=2 PORT=50061 bash scripts/run_one.sh
```

Full 50-round run for a fresh seed, within SLURM allocation:

```bash
SEED=64 RUN_GROUP=shadow PROPERTY_VALUE=0 AGG_METHOD=mean GATE_ENABLED=1 TARGET_CLIENT=client2 TARGET_LABEL=2 NUM_ROUNDS=50 PORT=50061 bash scripts/run_one.sh
```

Do **not** use the same result path for smoke tests and full runs: the script uses a PASS marker. Use a separate copy or a distinct seed for smoke testing. Do not delete an incomplete run without inspecting it.

For all 10 seeds and 6 stages (sequential):

```bash
TARGET_CLIENT=client2 TARGET_LABEL=2 SEEDS='64 256 321 456 567 678 789 1024 2048 3141' NUM_ROUNDS=50 PORT=50061 bash run_all.sh
```

For another label, change `TARGET_LABEL=1` (DoS Hulk) or `TARGET_LABEL=3` (PortScan), subject to data sufficiency. The output path includes target client and label so different targets do not collide.

Evaluate (after collecting complete 50-round runs):

```bash
python evaluate_pftl_property_inference.py --client client2 --label 2 --aggregator 01_mean --gate gate_on
```

**Important:** For a method-to-method comparison, FedAvg and FedProto must use matching target client, class, and record-pool construction. The same class may not be feasible for every heterogeneous client.
