# Full-model FedAvg baseline — nine CIC-IDS-2017 clients

## Changes from the uploaded project

- The client already transmitted `model.get_weights()` (the entire CNN).
  We retain this full-model transmission and aggregation, not shared-layer-only aggregation.
- Added a mandatory **initialization barrier**. The server begins at round -1.
  All nine clients upload their initial entire model, the server computes a
  sample-weighted mean, and broadcasts one common initial model at round 0.
  Only after receiving that model do clients start local training.
- Subsequent rounds 0..29 aggregate full model weights with sample-weighted FedAvg.
- The initialization exchange is not counted as a training round and is excluded
  from server-side observed-client-update captures.
- Added `fedavg_base/scripts/verify_fullmodel.py`, which checks all 9 x 30
  per-client full-model updates and the aggregation log.
- Uses a NEW result directory to prevent confusing this baseline with prior runs.

## Run

Edit `experiment_config.py` (seed, rounds, paths). On your server:

    python run_fedavg.py

Then use the generated run directory:

    python fedavg_base/scripts/verify_fullmodel.py \
      fedavg_base/results_fullmodel_fedavg_9clients_fedmia_ready/seed_64 30

## Research interpretation

This is a full-model FedAvg **training and server-update capture baseline**.
It is NOT yet a completed implementation of FedMIA-I or FedMIA-II.
Those attacks require per-candidate, per-round measurements (loss and/or
cosine similarity between sample gradients and observed client updates),
a nonmember reference distribution across other clients, and multi-round
membership scoring. Do not label existing Plato/CatBoost or ML-Leaks
prediction attacks as FedMIA.

The original CNN contains BatchNormalization; this baseline aggregates
its complete weights, including non-trainable state, using sample-weighted
averaging. For strict textbook FedAvg comparison, consider controlling BN
behavior consistently across methods. The pre-existing client MIA
evaluations and preprocessing are retained, not revalidated here.

No dataset is bundled. Runtime execution requires the nine CSV files and
the Python dependencies on your server.
