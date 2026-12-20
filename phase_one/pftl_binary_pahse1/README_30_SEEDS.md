# PFTL binary Phase One — 30-seed run

The original CNN architectures, data splitting logic, gamma blending, eight rounds, and shared-layer aggregation are retained. Each seed runs one aggregator and six concurrent clients, with distinct result folders.

## Run on HPC

```bash
cd /path/to/pftl_binary_pahse1
source /nfs/aalqahtani/venv/bin/activate
bash run_pftl_30seeds.sh
```

Optional: `bash run_pftl_30seeds.sh --seeds 32 123` for a two-seed smoke test. Then run the full 30-seed command. To rebuild summaries without training: `bash run_pftl_30seeds.sh --summary-only`.

Each seed saves `results_30seeds/seed_<seed>/clientN/clientN_metrics.csv` (including final test), `clientN_comm.csv`, `clientN_local_global_macro_f1_by_round.csv`, and `run.log`; the aggregator saves `aggregator/server.log`, `aggregator_comm_log.csv`, and global shared weights.

Combined outputs: `results_30seeds/all_clients_final_test_30seeds.csv` (one row per completed seed/client), `summary_by_client_mean_std.csv`, `seed_completion_status.csv`.

A seed counts as completed only when **all six** clients produce exactly one final metric row at round 8 and eight communication rows each. Existing complete seeds are skipped. Incomplete seed directories are archived before rerunning. This does not measure CPU/RAM resource usage; do not use these CSVs to make CPU/RAM claims.

Port 50051 must be free before starting. For failures, inspect `results_30seeds/seed_<seed>/clientN/run.log` and `aggregator/server.log`. The runner stops its own processes after each seed; it does not terminate unrelated PFTL jobs.

Environment overrides: `CSV_PATH_CLIENT1` ... `CSV_PATH_CLIENT6` for dataset files; `PFTL_RESULTS_DIR` for output root. Requires TensorFlow, numpy, pandas, scikit-learn, grpcio and protobuf compatible with generated gRPC stubs.

Default seeds: 32, 123, 12, 999, 308, 5, 77, 45, 101, 190, 17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096, 64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141.

## November 29 compatibility repair

- `client2_PFTL.py` now measures and logs `train_time_sec` per local training round, matching the other five clients. Model, split, optimization and aggregation logic are unchanged.
- The runner accepts either `prec_bin/rec_bin/f1_bin` or `prec1/rec1/f11`, checks the same final held-out metrics, and accepts older Client 2 communication logs that lack training-time measurements. For those old logs, training time is **blank**, not zero. New Client 2 runs record training time.
- Inspect results without training: `bash run_pftl_30seeds.sh --diagnose --seeds 32`.
- Verify existing results without training: `bash run_pftl_30seeds.sh --summary-only --seeds 32`.
- Test a new seed: `bash run_pftl_30seeds.sh --seeds 123 --fail-fast`.
- All 30: `bash run_pftl_30seeds.sh`. Completed validated seeds are skipped.
- Before replacing your HPC folder, back up its current scripts and results. Do **not** overwrite the HPC `results_30seeds` folder with the bundled example results, which are an older snapshot.
