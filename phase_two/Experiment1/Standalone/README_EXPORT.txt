Each client saves results/seeds/clientN/final_test.csv, per_class.csv, confusion_matrices.csv for ALL seeds.
Run each script from its original location with standalone_seed_results.py alongside it.
To recover past runs without retraining: python recover_standalone_seed_csv.py
Check terminal for [CENTRAL CSV] Saved seed N for clientN ...
If missing, inspect traceback or check whether the run reached test evaluation.
Optional override: export STANDALONE_SEEDS_DIR=/your/results/seeds
