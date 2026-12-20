# Phase One sensitivity — research release

This directory was recovered from the supplied sensitivity.zip. Source files, original documentation, experiment configs, CSV results, analysis tables and figures, and model parameter summaries were retained without changing their bytes. Dataset copies, model checkpoints, runtime logs, caches, failed-attempt text and .bak versions were excluded; keep the original archive separately. No training was rerun during packaging.

## Dataset paths

The six CSVs originally in sensitivity/datasets/phase_one_datasets are recorded in DATASET_SHA256.csv. Use the repository's datasets/phase_one_datasets directory only after checking the SHA-256 values. The original code contains absolute local paths. For the main launcher, pass the repository data directory explicitly:

    cd phase_one/sensitivity
    python run_sensitivity.py --experiment reference --seeds 64 --data-dir ../../datasets/phase_one_datasets

The standalone launcher also accepts --data-dir; from its own directory use ../../../datasets/phase_one_datasets. See the original README.md for requirements and execution details. The direct client scripts also accept CSV_PATH_CLIENT1 through CSV_PATH_CLIENT6.

## Results

The archived PFTL completion-status CSVs report 10 completed seeds in each of 14 result folders (140 setting/seed combinations). Some collected filenames contain 30seeds as a historical naming convention; use the actual seed column and completion status for analysis. A result-folder count is not a count of uniquely configured experiments, since some folders may duplicate reference runs.

Static/adaptive and epsilon source files are preserved as received; their end-to-end behavior was not retested.
