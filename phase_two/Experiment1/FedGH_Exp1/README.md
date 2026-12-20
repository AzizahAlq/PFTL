# FedGH — Experiment 1

Restored from your FedGH_Exp1.zip (2026-11-17). Six separate client
modules use one single-process coordinator and train local CNNs; the server trains
a shared head on per-client class means. Defaults: 20 rounds, 1 local epoch, 5 header
epochs, Adam 0.001, 8-D embedding. Balanced local CE weights were added for the common
protocol. Class means are not sample-count weighted during header training. Logical
payload bytes count float32 prototypes, int64 class IDs, and header tensors including
initial and post-round broadcasts; not network wire traffic. No raw examples shared.

All six clients load the same canonical mapped datasets, precomputed split seed 42,
features and training seeds as the other methods. See the root README for commands.

Training is not validated end-to-end; run the one-round smoke test first.
