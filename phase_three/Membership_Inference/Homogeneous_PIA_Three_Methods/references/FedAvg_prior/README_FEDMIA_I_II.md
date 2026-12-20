# FedMIA-I / FedMIA-II evaluation (nine-client full-model FedAvg)

This project retains the original full-model FedAvg client, server, and launcher.
`run_fedmia_i_ii.py` is an independent TensorFlow **FedMIA-style adaptation** of the
CVPR 2025 FedMIA attacks. It is **not a verified line-by-line reproduction** of the
authors' PyTorch repository or a claim of reproducing their numerical results.

## What it computes

* FedMIA-I: each candidate's cross-entropy loss on each of the nine post-local-training
  models at each round; lower target loss relative to eight peer clients indicates membership.
* FedMIA-II: per-record loss gradient at the pre-round global model, cosine with the
  **negative** local-model update for each client; larger target alignment relative to peers
  indicates membership.
* Both: peer (non-target-client) Gaussian mean/std per record per round, target
  z-score averaged over rounds. A score is NOT a calibrated probability.
* Candidate membership labels come exclusively from reproducible client train/test splits,
  with duplicate-content nonmembers removed. Ground truth is used only for evaluation.
* Results: per-client AUC, MIA TPR@FPR=0.1%, 1%, 5%, attack accuracy at score zero,
  record scores, ROC CSVs and plots.

## Prerequisites

- Python environment with tensorflow, grpcio, numpy, pandas, scikit-learn, matplotlib.
- Nine client CSV files at `/nfs/aalqahtani/PFTL/datasets/phase_three_datasets/`
  (change `experiment_config.py` if needed).
- Completed FedAvg run at:
  `fedavg_base/results_fullmodel_fedavg_9clients_fedmia_ready/seed_64/`
  containing client split manifests, server `global_shared_round_000.pkl` through
  `global_shared_round_029.pkl`, and `server/observed_client_updates/round_000_client1.npz`
  through `round_029_client9.npz`.
- The ZIP does **not** include user datasets or prior HPC results. Copy/link the completed
  run from your previous project. The script fails clearly if inputs are missing.

## Run

```bash
cd /nfs/aalqahtani/PFTL/phase_three/FedAvg_FullModel_9Clients_FedMIA_I_II
# link existing completed run instead of copying large results:
mkdir -p fedavg_base
ln -s /nfs/aalqahtani/PFTL/phase_three/FedAvg_FullModel_9Clients_FIXED/fedavg_base/results_fullmodel_fedavg_9clients_fedmia_ready fedavg_base/results_fullmodel_fedavg_9clients_fedmia_ready

# Smoke test (one target client, two rounds):
python run_fedmia_i_ii.py --clients 1 --rounds 2 --samples-per-side 4

# Full evaluation (can be computationally expensive, especially FedMIA-II):
python run_fedmia_i_ii.py --seed 64 --rounds 30 --samples-per-side 20 --attack both
```

If results already live under the COMPLETE project, use `--run /absolute/path/to/seed_64`
instead of the symlink. Do not replace an existing results directory with a symlink.

## Outputs

`fedmia_results/seed_64/fedmia_summary.csv`
`fedmia_results/seed_64/fedmia_record_scores.csv`
`fedmia_results/seed_64/clientX_FedMIA-I_roc.csv` (and II)
`fedmia_results/seed_64/FedMIA-I_roc.png` (and II)
`fedmia_results/seed_64/methodology.json`

## Research caveats

The evaluation is *retrospective and privileged*: the evaluator accesses candidate records
and membership labels to audit an otherwise server-observed training trajectory. Server-side
observations are model updates; access to candidate records must be justified in the
threat model. The Gaussian z-score implementation is a FedMIA-style approximation and
requires methodological verification against the authors' official source before claiming
exact FedMIA reproduction. Interpolation of TPR at 0.1% FPR with ~20 nonmembers is
not a reliable low-FPR estimate; use many more disjoint nonmembers for publication.

Reference: Zhu et al., FedMIA, CVPR 2025.
Official implementation: https://github.com/Liar-Mask/FedMIA
