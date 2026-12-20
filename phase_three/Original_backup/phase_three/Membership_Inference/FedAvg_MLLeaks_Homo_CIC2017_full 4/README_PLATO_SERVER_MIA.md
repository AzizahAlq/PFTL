# Nine-client FedAvg + Plato-style server-executed prediction MIA

All nine clients (1–9) participate in FL (`experiment_config.py`).

The existing `fedavg_base/scripts/summarize_results.py` searches for a legacy
`fedavg_base/results/seed_*/client*/client*_mia.json` layout and therefore can
report zero even when newer experiments have results elsewhere.

Run:
1. `python run_fedavg.py` (requires dataset CSVs on your server)
2. `python run_plato_server_mia.py`
3. `python summarize_server_mia.py`

The server attack uses CatBoost as in Plato `lib_mia/mia.py`, with 200 iterations,
depth 2, learning rate 0.5, and sorted prediction probabilities. It trains on
other clients' prediction exports and evaluates on the held-out client. This is
cross-client attack transfer, NOT a separately trained shadow model.

**Important:** This is a server-*executed* prediction-based MIA, not a privileged
server update-based MIA. The FL server only receives shared-layer weights in this
project and cannot infer global CNN probabilities without a model capable of
inference. Prediction exports are produced by client-side MIA evaluation and
are not automatically server-observable. Treat server access to those exports
as an explicit experimental assumption, not as an ordinary FedAvg capability.

True membership labels must be evaluator-only. Do not give exact training
indices or membership labels to the attack classifier. The server capture audit
`run_all_adversaries.py` remains a separate tool; it does not compute MIA.

To run with fewer available prediction files for preliminary testing, edit
`REQUIRE_ALL_NINE = False` inside `run_plato_server_mia.py`; this does not
change the nine-client FL participation requirement.
