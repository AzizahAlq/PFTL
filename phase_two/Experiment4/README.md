> **Revised 1,000-per-class protocol:** Start with [START_HERE.md](START_HERE.md). The original cluster data are unavailable; this version reconstructs 15,000 distinct records from the recovered 200,000-row CIC-IDS-2017 source. Do not mix these results with the 1,100-per-class version. Source-row IDs are now included and excluded from features. The previous notes about source data provenance below are historical.

# Experiment 4 — disjoint attack-label clients (CIC-IDS-2017)

Five methods: Standalone, FedProto, FedGH, AlignFed, Adaptive PFTL.
The uploaded Experiment4(2).zip contained zero-byte client and server code.
The three existing methods were recovered from the December 10 standardized
Standalone, PFTL and FedProto archives; only active scripts were used, not
historical outputs. FedGH and AlignFed are disjoint-label adaptations of the
Experiment 3 implementations, using the original Experiment 4 PFTL backbones.

## Design

| Client | Architecture | Local labels (local IDs 0,1,2) | Global semantic IDs |
|---|---|---|---|
| 1 | MLP | BENIGN, DDoS, PortScan | 0,1,2 |
| 2 | CNN | BENIGN, Bot, FTP-Patator | 0,3,4 |
| 3 | LSTM | BENIGN, SSH-Patator, DoS Hulk | 0,5,6 |
| 4 | Transformer | BENIGN, DoS GoldenEye, DoS slowloris | 0,7,8 |
| 5 | MLP | BENIGN, DoS Slowhttptest, Web Attack - Brute Force | 0,9,10 |

Each client has 3300 rows, 1100 per local class, 78 features. BENIGN is shared;
attack-label sets are disjoint. The global ID order follows the original
dataset's global_label_map.csv, not the alphabetical ordering in older
FedProto code. The CSVs in the earlier supplied archive were truncated;
**use the complete original client01.csv through client05.csv on your Mac.**
No datasets or previous results are bundled.

- Fixed stratified 70/15/15 split (2100/450/450; 700/150/150 per class);
  split seed 42, two-stage train-vs-temp then validation-vs-test, matching the recovered Exp4 design.
- Train-only median imputation and StandardScaler. Saved row-position manifests,
  source CSV SHA-256, preprocessing parameters and split hashes. No source-row
  ID exists in the original CSV header, so cross-client record disjointness is
  not independently proven by this package.
- Same 30 training seeds as previous experiments: 32, 123, 12, 999, 308,
  5, 77, 45, 101, 190, 17, 42, 88, 202, 314, 512, 777, 888, 2026, 4096,
  64, 256, 321, 456, 567, 678, 789, 1024, 2048, 3141. 50 rounds/epochs,
  1 local epoch per round, batch 128, 8-dimensional interface. Original
  standalone, FedProto and PFTL backbones and settings kept. FedProto sends
  class-specific means keyed by global semantic IDs; its clients use a
  single forward pass for representations/logits (corrected clients 2–5).
  PFTL exchanges only shared Dense(8); adaptive gamma and validation Macro-F1
  gate epsilon .001 retained. No round-zero global candidate is exposed until
  the first complete aggregation (removes first-arrival race).
- FedGH: 11-output shared header trained on one mean representation per
  (client, observed class); Adam .001 for local updates, server SGD .01
  one pass per round. Local CE and final test restrict logits to that
  client's 3 valid classes. Client backbones are private.
- AlignFed: seed-specific fixed 11×8 global unit-sphere targets;
  local classification CE over 3 known classes plus per-class cosine
  alignment (temperature 1, lambda 20 toward 2, exponential anneal),
  SGD .01/momentum .5. Full global classifier is sample-weight averaged
  (unobserved columns retain downloaded values), not the private extractor.
  Each local evaluation is masked to 3 known classes. These are adaptations
  for disjoint labels; do not describe the added baselines as unmodified
  official implementations or unrestricted 11-class test classification.
- All methods retain local validation and final held-out local test metrics.
  Server is bound to localhost in batch runs. Pickled payloads are for trusted
  local processes only, not public exposure.
- The combined results CSV normalizes accuracy, macro/weighted precision,
  recall, F1 and serialized payload accounting (not TCP/wire bytes).
  FedProto downloads before training rounds 0–49; PFTL receives aggregated
  snapshots 1–50; AlignFed also downloads initial header/targets.
  Observed downloads include polling replies. Standalone has zero communication.
- 150 method/seed runs, 750 client-level final results if all succeed.

## RunPod: first check and smoke run

On the GPU, enter this folder (do not run a SLURM batch script).
Set this to the directory that actually contains the five original CSVs:

    export DATASET_DIR="$HOME/PFTL_2/datasets/phase_two_datasets/DISJOINT_ATTACK-LABEL_dataset_1000"
    python fixed_protocol.py check-data
    python -m pip install -r requirements_experiment4.txt
    bash regenerate_proto.sh
    python fixed_protocol.py prepare
    bash run_experiment.sh all --seed 32 --rounds 1 --tag smoke --execute

The requirements preserve TensorFlow 2.16.2; this assumes your already-working
RunPod TensorFlow/CUDA environment. Do not replace CUDA drivers. If all five
smoke runs finish, start a separate production tag:

    bash run_local_30_seeds.sh

Or specific methods/seeds:

    bash run_experiment.sh FedGH --seed 32 123 --execute --resume
    bash run_experiment.sh AlignFed --seed 32 123 --execute --resume
    python collect_fixed_results.py --tag matched30

Use tmux to keep a batch alive through an SSH disconnection. Results:
results/matched30/<method>/seed_<seed>/clientN/seed_<seed>/.
Logs: results/matched30/<method>/seed_<seed>/clientN/run.log.
Set RESULTS_ROOT and SPLIT_DIR to verified persistent mounted directories
if available, and back up results before stopping or terminating the pod.
Completed runs are validated on resume; partial runs are not overwritten.
Move a failed run directory aside first or choose a fresh tag. For different
experimental settings use a separate tag.

## Validation limitations

Python sources and shell syntax checked; synthetic 3300-row-per-client data
tested for fixed split hashes, class balance, feature count and preprocessing.
No TensorFlow/gRPC runtime or full original datasets in this editing workspace:
the actual GPU one-round smoke test is mandatory before the full run.
No measured training results are supplied.
