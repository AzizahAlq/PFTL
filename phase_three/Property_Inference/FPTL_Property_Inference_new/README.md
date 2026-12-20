# Experiment 5B — Controlled Property Inference (20 Seeds, Resume Supported)

This package is adapted from `PFTL_exp5B_v2.zip`. The original nine-client architectures and aggregator are retained. Only `client1` receives the controlled training property (class ID 3 prevalence of 5% or 15%). All other clients train on their unchanged partitions.

**Important:** The execution scripts must skip previously completed seeds and run only missing configurations. Existing successful results must never be overwritten.

## Settings

- 20 training seeds:
  `64 256 321 456 567 678 789 1024 2048 3141 32 123 12 999 308 5 77 45 101 190`
- Fixed data split seed: `123`.
- 50 communication rounds and nine clients.
- Six stages: Mean ON, Mean OFF, Median ON, Median OFF, Trimmed Mean ON, Trimmed Mean OFF.
- Each stage: 20 seeds × 2 property values × 2 record pools = 80 federated learning runs.
- Full experiment: 480 runs.
- Shadow and heldout use disjoint record pools, but runs across seeds reuse pools and are not record-independent.
- `privacy_property.py` is invoked after the 70/15/15 split and before scaler fitting for Client 1 only.
- Validation and test partitions remain unchanged.
- `PRIVACY_EVAL=1` enables server-side recording of accepted client updates.

## Resume and Skip Completed Seeds

Before starting any configuration, the launcher must check whether the corresponding run directory contains a valid `PASS` completion marker.

1. If `PASS` exists and the expected outputs are valid, print `SKIP completed run` and continue to the next configuration.
2. If the run directory does not exist, create it and execute