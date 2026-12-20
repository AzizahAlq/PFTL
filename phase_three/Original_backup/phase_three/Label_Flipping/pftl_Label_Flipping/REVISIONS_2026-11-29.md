# PFTL Experiment 5 — strict-round and gate-weight revisions

This package is a **new copy** of the supplied PFTL experiment. The existing server experiment and previous results were not modified.

## Changes in all nine `code/pftl_client*.py` scripts

1. Gate ON: when clean validation Macro-F1 for mixed weights is at least `EPS=0.001` above local Macro-F1, keep mixed weights; otherwise restore local weights. Gate OFF: keep mixed weights with gamma fixed at 0.50. **The algorithm and gate criterion are unchanged.**
2. After gate selection, read `self.get_shared()` from the actual installed model and verify that its arrays match the selected local/mixed arrays before uploading. Those installed weights remain the starting shared weights for the next local-training round.
3. Never relabel rejected/stale updates with a different server round. Rejecting an update raises an error.
4. The synchronization barrier now accepts **only** the exact next round. A skipped round or timeout raises an error instead of silently continuing.
5. Require a fresh server at round 0, and require exact client/server round agreement before local training.
6. Add `gamma_used_for_mixing` and `gamma_next_round` to each client's `*_local_vs_global_curve.csv`. Existing `gamma_global` columns refer to the **updated next-round** gamma, not the gamma used to create that round's mixed candidate.

## Not changed

- Nine heterogeneous client architectures, training data, clean validation/test, label-flipping settings, loss, optimizer, local epochs, seed configuration, mixing equation, epsilon, eta, tau, aggregation methods, and existing client-upload policy.
- Server-side aggregator implementation, launcher logic, and historical CSV files.
- Gate ON versus OFF remains a **combined gate + gamma-adaptation comparison** (Gate OFF fixes gamma). This does not isolate the gate effect alone.

## Validation completed

- `python -m compileall -q code`: passed for all nine clients.
- `bash -n scripts/run_one.sh` and `bash -n scripts/run_all.sh`: passed.
- Static checks for strict round checks, weight verification, and gamma fields: passed.

**Not run:** full TensorFlow/gRPC federated experiments or paired performance evaluation (requires your server, datasets, and runtime dependencies). These fixes should be tested in a new output directory before a full batch.

## Suggested server commands

Extract this ZIP to a **new directory** (not over the currently running experiment). Then:

```bash
cd /path/to/pftl_lf
python -m compileall -q code scripts
bash -n scripts/run_one.sh
SEED=64 METHOD=mean GATE=on MALICIOUS=0 ROUNDS=50 PORT=50059 bash scripts/run_one.sh
```

Run only on a free port, and do not run against an already-started aggregator. A failed/incomplete run must be inspected before retrying.
