# Phase One FedClassAvg (classifier-only aggregation)

Target directory: `/nfs/aalqahtani/PFTL/phase_one/baselines/fedclassavg`
Dataset directory: `/nfs/aalqahtani/PFTL/datasets/phase_one_datasets`

Preserves the original client model and classifier-only aggregation. Uses the original 8 rounds by default and original 80/10/10 split logic (inspect client scripts). Intermediate metrics now use validation data; the final phase uses the held-out test set. The same seed is applied to split and training, as in the uploaded code. Run each seed in a separate process group, never concurrently on the same port.

Run from target directory:

    python run_fedclassavg_30_seeds.py --seeds 32
    python run_fedclassavg_30_seeds.py --skip-completed
    python collect_fedclassavg_results.py

The collector requires a SUCCESS marker and six unique final rows, and writes `fedclassavg_all_30_seeds.csv`. No missing rows are fabricated. Inspect `results_30seeds/seed_32/client4.log` on failure. Back up existing files before replacing. Do not mix these new results with old logs.

Scientific caution: FedClassAvg aggregates only `clf`; this is not full-model FedAvg. Input dimensions may vary through Conv1D + global pooling, but semantic feature alignment is not guaranteed.

Verification: Python syntax compiled; training was not run on the HPC datasets.
