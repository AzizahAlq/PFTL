FedProto prototype-only property inference. Port 50054. 9 clients, 50 rounds, 20 seeds, Client 1 Injection class 3 5% vs 15%, 2000 records. Shadow and heldout pools disjoint within the fixed original training split; records reused across seeds. Training-only property changes. Original FedProto aggregation with class counts unchanged; attacker input ONLY ordered 10 x 8 class prototypes from final round.

Run: PYTHON="$(command -v python)" bash scripts/run_all.sh

Run one seed: SEEDS_OVERRIDE="64" PYTHON="$(command -v python)" bash scripts/run_all.sh

IMPORTANT: First verify your dataset paths and run one seed before all 20. Never run multiple launches concurrently on port 50054. Results go to analysis/property_inference_results.csv. Incomplete run directories require manual inspection. This is a code adaptation, not an empirically validated run.
