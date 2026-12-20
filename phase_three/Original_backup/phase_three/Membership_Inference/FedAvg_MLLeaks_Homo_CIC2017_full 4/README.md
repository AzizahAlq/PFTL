# FedAvg homogeneous CIC-IDS-2017 — ML-Leaks

This package preserves the uploaded FedAvg source and adds target prediction export to `fedavg_base/code/mia_shared_layer.py`.

## Training and export
Run your existing FedAvg launcher. At the end of each client run, `run_mia` now saves a `*_mlleaks_predictions.npz` file alongside its MIA JSON, containing member and nonmember class probabilities.

The existing sample indices file does NOT contain probabilities. Old runs without checkpoints must be rerun to export predictions.

## Evaluate
From the project root:

```bash
python mlleaks_evaluate.py --target /path/to/client1_mia_mlleaks_predictions.npz --client client1 --seed 64 --output results/mlleaks
```

This executes Adversary 3 (top-1 confidence).

For all three adversaries, also supply prediction bundles produced by INDEPENDENT shadow and transfer-source models:

```bash
python mlleaks_evaluate.py \
  --target /path/to/target_predictions.npz \
  --shadow /path/to/independent_shadow_predictions.npz \
  --transfer /path/to/independent_transfer_predictions.npz \
  --client client1 --seed 64 --output results/mlleaks
```

Adversary 1: train a membership classifier on shadow-model outputs; evaluate on target outputs.
Adversary 2: train a membership classifier on source-model outputs from a distinct dataset/domain; evaluate on target outputs.
Adversary 3: top-1 confidence ROC-AUC on target outputs; no classifier training.

**Important:** The ZIP does not yet include automatic training of independent shadow and transfer-source FedAvg models. Do not claim A1 or A2 ran unless their independent prediction bundles exist. Never reuse target training records as shadow training records. All exported probabilities must come from final trained models. Audit member/nonmember pool separation.

This evaluator uses modern scikit-learn instead of the legacy Theano/Lasagne dependencies. The attack classifier is logistic regression on sorted top-3 probabilities. It is an adaptation of the ML-Leaks method, not an exact reimplementation of the original Lasagne classifier.

`run_one.sh` may skip previously PASS-verified seeds. Use a fresh results directory for a new run rather than overwriting old results.

## NEW: train and run Adversaries 1, 2 and 3

This package now includes `attacks/train_independent_source.py` and
`run_all_adversaries.py`. They train two *independent CNN surrogate models*
using the same CNN architecture definition as the FedAvg client, but trained
locally on independent source CSVs. This is NOT a federated shadow FedAvg
training run. Do not describe the surrogates as FedAvg shadow networks.

After running FedAvg with prediction export enabled, from project root:

```bash
python run_all_adversaries.py \
  --target-predictions fedavg_base/results_fedavg/seed_64/client1/client1_mia_mlleaks_predictions.npz \
  --target-csv /nfs/aalqahtani/PFTL/datasets/phase_three_datasets/cic2017_client01.csv \
  --shadow-csv /nfs/aalqahtani/PFTL/datasets/phase_three_datasets/cic2017_client02.csv \
  --transfer-csv /nfs/aalqahtani/PFTL/datasets/phase_three_datasets/cic2017_client03.csv \
  --client client1 --seed 64 --epochs 30 \
  --output results/mlleaks
```

The source files MUST contain records disjoint from the target client's
training and evaluation records, and ideally disjoint from each other.
Distinct filenames alone do not prove disjointness. The training script
attempts a row-hash overlap check when feature schemas match and refuses
detected overlaps. Verify data provenance separately when schemas differ.

Adversary 1 uses shadow predictions; Adversary 2 uses transfer-source
predictions; Adversary 3 uses target top-1 confidence. Each bundle has
member/nonmember probabilities and an accompanying provenance JSON.

The evaluator uses a logistic regression membership classifier on the
top three sorted probabilities for A1 and A2. It reports ROC-AUC,
accuracy, precision/recall/F1, TPR@1%FPR, TPR@5%FPR and confusion matrix.

### Methodology limitations

- These are independent **standalone CNN surrogates** using the FedAvg
  client CNN architecture, not federated shadow-model training.
- A2 is cross-client/domain transfer, not necessarily the original
  paper's cross-dataset CIFAR-10/News setting.
- Results are not a faithful reproduction of every ML-Leaks paper detail;
  describe them as adapted ML-Leaks-style attacks.
- For a fair cross-method comparison, use the same source datasets,
  splits, training budgets, seeds, class mapping, attack feature
  representation, and target evaluation records.
- The code has been syntax-checked but not run on KFUPM datasets.
