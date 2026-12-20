# Nine-client FedAvg with server-observed updates

Run:
```
python run_fedavg.py
python run_all_adversaries.py
```

All experiment settings are in `experiment_config.py`. The Python launcher
internally passes configuration to the existing client/server processes; the user
does not need to specify environment variables or CLI arguments.

All clients 1–9 participate in FL. The server stores individual shared-layer
tensors as `server/observed_client_updates/round_XXX_clientN.npz`, before aggregation.

**Scientific limitation:** This package adds server-side observation and an
audit, not a validated server-side membership inference attack. The previous
three ML-Leaks black-box adversaries are not valid privileged update-based
attacks merely because they execute on the server. Client datasets and true
membership labels are not exposed to the server. Building an actual server-side
MIA requires specifying a candidate-record knowledge model, a compatible
attack score (e.g., update/gradient alignment), and evaluation-only ground truth.
Do not report server-side MIA AUC from this capture-only implementation.

Previous 7-client results are kept in separate result directories.
