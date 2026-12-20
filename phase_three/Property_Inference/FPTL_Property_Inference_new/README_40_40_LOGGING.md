# PFTL property inference: 40 shadow / 40 heldout

Target: client1. Mean aggregation + gate ON is stage 1.
The 20-seed default in `scripts/run_stage.sh` produces 20 seeds x 2 groups x 2 property values = 80 federation runs.

Run from a **SLURM compute allocation** with your configured Python environment:
`bash scripts/run_stage.sh 1`

Evaluate only after 80 PASS runs:
`python analysis/evaluate_property_inference.py --root .`

Each completed run retains server and client process logs, per-client final metrics, and `all_clients_final_metrics.csv` (9 clients). Existing incomplete runs are not overwritten.

Note: 40/40 is a count of attack observations, not 40/40 independent data pools. The evaluator uses the final-round target-client shared-layer update.
