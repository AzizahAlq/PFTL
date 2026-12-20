# FedProto property inference: 40 shadow / 40 heldout

Target: client1. 20 seeds x 2 groups x 2 property values = 80 federation runs.
Run from a **SLURM compute allocation** with your configured Python environment:
`bash scripts/run_all.sh`

The launcher saves nine client logs, server logs, and `all_clients_final_metrics.csv` per successful run. Existing incomplete runs are not overwritten.

Evaluator requires exactly 40 shadow and 40 heldout observations and uses final-round client1 prototype matrix. LogisticRegression(max_iter=2000, random_state=123) matches PFTL.

This is a protocol-specific comparison; payload feature dimensions differ. Verify the same property definition, data source, and disjointness before making comparative privacy claims.
