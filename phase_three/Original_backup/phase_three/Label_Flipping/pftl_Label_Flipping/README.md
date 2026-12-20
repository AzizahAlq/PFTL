# Phase Three — PFTL Label-Flipping

Organized from the uploaded Experiment5_PFTL_Label_Flipping.zip. This package contains **PFTL only**; FedProto requires its own uploaded source.

## Layout
- `code/`: aggregator, nine heterogeneous clients, protobuf
- `scripts/`: single-run and 20-seed batch launchers
- `analysis/`: original analysis and validation utilities (not yet refactored)
- `results/`: newly generated run outputs
- `logs/`: batch launcher log
- `legacy/`: original baseline source and old launchers; NOT used by the new PFTL batch

## Experiment
- 9 clients: MLP, CNN, LSTM, Transformer, MLP, CNN, LSTM, Transformer, MLP
- Methods: mean, median, trimmed_mean; validation gate on/off
- Malicious clients: 0, 1, 2, 3 of 9; first N clients are malicious
- Label-flip rate: 100% for malicious clients, as in the uploaded runner
- 50 rounds, 20 seeds, 3 x 2 x 4 x 20 = 480 runs
- Dedicated port 50055 (property-inference ports remain unchanged)
- Dataset: /nfs/aalqahtani/PFTL/datasets/phase_two_datasets/ton_iot_10_virtual_clients

## Before running
Check that the old experiment is not currently running; **do not replace files in a running directory**. Extract the ZIP to a NEW staging directory first. Verify environment has grpcio >= 1.76.0 and matching protobuf runtime.

```bash
cd /nfs/aalqahtani/PFTL/phase_three/Experiment5_PFTL_Label_Flipping
python -m compileall -q code scripts
bash -n scripts/run_all.sh
ss -ltn | grep ':50055 ' || echo 'Port 50055 free'
SEEDS='64' bash scripts/run_all.sh   # runs 24 configurations, not a one-run smoke test
```

For exactly one smoke test:
```bash
bash scripts/run_one.sh --seed 64 --method mean --gate on --malicious 0 --rounds 50 --port 50055
```

Then full batch (only after verifying the smoke test):
```bash
nohup bash scripts/run_all.sh > logs/all_stages.log 2>&1 < /dev/null &
```

The batch skips verified `PASS` directories and blocks incomplete existing runs instead of overwriting them. Successful runs require nine zero exit codes and nine final-metrics and FPR files. This verifies output presence, not scientific validity. Do not move legacy run data without separately backing it up.

**Important:** This ZIP does not include the large historical `runs_baselines/` outputs or historical `pftl_logs/`; they remain in your original archive. Original analysis utilities are included but may still expect legacy output paths.
