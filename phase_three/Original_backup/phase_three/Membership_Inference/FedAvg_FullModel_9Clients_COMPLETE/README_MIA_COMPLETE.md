# Full-model FedAvg + offline prediction-based MIA

## Existing FL training
`python run_fedavg.py`

The MIA pipeline requires the completed FedAvg run, including nine final
`clientN_final.weights.h5` checkpoints, split manifests and the `PASS` marker.
It does not rerun FedAvg training.

## Run measured prediction-based MIA
`python run_complete_mia.py`

This generates `clientN_mlleaks_predictions.npz` files for all nine clients
and then `server_mia_results/seed_64/plato_server_mia_all_clients.csv`.

The classifier uses sorted posterior probabilities. It trains on predictions
from eight clients and tests on the held-out ninth client. It computes ROC-AUC,
attack accuracy, TPR at 1% and 5% FPR, and confusion matrix. The default
classifier is scikit-learn HistGradientBoostingClassifier (CatBoost optional).

IMPORTANT SCIENTIFIC SCOPE:
This is a **privileged offline prediction-based membership inference**
evaluation: the exporter reads each client's training/test data and saved
checkpoint to obtain model predictions. It is **not server-only FedMIA-I or
FedMIA-II** and must not be reported as such. Training/test split membership
labels are used only by the evaluator, never as attack features.

The script excludes exact train/test feature+label duplicates from candidate
nonmembers, but does not establish disjointness across all clients or ensure
no related/near-duplicate records. The checkpoint must correspond to the same
dataset version and split seed. Check dataset provenance before publication.

If the original run used a different SPLIT_SEED, specify it:
`python run_complete_mia.py --split-seed 42`

To regenerate exports:
`python run_complete_mia.py --force`

`train_independent_source.py` is a separate optional shadow/transfer experiment,
not a prerequisite for this prediction-based evaluator.

No ROC-AUC results are included in the ZIP: they require your HPC checkpoints.
