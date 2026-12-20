# Phase Two PFTL — Experiment 1 ablation and sensitivity (10 matched seeds)

Six original heterogeneous multiclass CNN clients, PFTL only. This standalone
package uses the active Experiment 1 training scripts and the exact same
mapped CSVs, architecture, optimizer, client-specific batch sizes, fixed
partition logic and strict six-client aggregator as the updated main experiment.

## Study design

- 10 matched training seeds: 32, 123, 12, 999, 308, 5, 77, 45, 101, 190
  (the first ten of the agreed 30-seed list). Split seed 42, stratified
  70/15/15; 20 rounds, one local epoch per round.
- Batch sizes C1–C6: 1024, 1024, 512, 2048, 256, 256, respectively.
  Original Adam learning rate .001, private adapter 16, shared Dense(8),
  gamma bounds [0.1, 0.9], gamma global initial .5, epsilon .001,
  eta .05, tau .05. Only the shared layer is federated.
- Retains the Experiment 1 adaptive equation:
  delta = validation F1(mixed) - validation F1(local);
  gamma_g <- clip(gamma_g + eta*tanh(delta/tau), .1, .9).
  The validation gate uses F1(mixed) >= F1(local) + epsilon. Gamma uses raw
  delta, not delta minus epsilon, matching the six original active clients.
  Round one is local bootstrap; no adaptive update occurs before a real
  global candidate exists. For initialization 0 or 1, the first real
  candidate uses precisely that boundary; subsequent adaptive gamma is clipped.
  This deliberately differs from the old code that clipped after bootstrap even
  before observing a global candidate. Default .5 is unchanged by this fix.
- Train-only scaling and identical original input columns/labels for every
  setting. Full held-out test is evaluated once per completed run. Do not
  choose final main hyperparameters from the test-set results.
- All optional visualization/probe exports are disabled during sweeps to save
  rental time; original raw final metrics, per-class metrics, predictions,
  confusion matrices, per-round curves and communication logs remain.

## Main suites (Appendices E and F)

| Suite | Settings |
|---|---|
| gamma-init | Initial gamma_global = 0, .5, 1; adaptive gamma and gate remain enabled |
| epsilon | epsilon = 0, .001, .003, .010; eta=.05, tau=.05 |
| eta-tau | eta=.05 with tau=.01,.02,.05; tau=.02 with eta=.01,.02,.05 |
| hyperparameters | epsilon + eta-tau |
| paper | gamma-init + hyperparameters |

The source manuscript's Appendix E/F.1 use six clients; Table F.36 used nine.
At the user's request all new settings (including eta/tau) run on Experiment 1's
six clients and ten matched seeds, not the nine-client original table or the
old single-seed diagnostics. Report these as NEW sensitivity results. Exact
duplicate configurations shared between suites are executed once per seed
if the same tag is used. The paper suite contains 10 distinct configurations:
100 six-client federations, 600 final client rows, 12,000 client-round records.

## Optional ablations (new experiments)

| Suite | Settings |
|---|---|
| components | full PFTL, static gamma=.5 with gate, adaptive without gate, static without gate, fixed gamma=0 without gate, fixed gamma=1 without gate |
| ablation | gamma-init + components |
| shared-dim | shared dimension 4, 8, 16, 32 (private dimension fixed 16) |
| validation-size | full frozen validation pool, nested one-third and two-thirds subsets |
| all | all 20 distinct settings |

Gate-disabled settings always install the candidate after round-one local
bootstrap. Fixed gamma=0 is a local-only **shared-layer blending** control
that still participates in the federation; it is not the communication-free
Standalone baseline. Fixed gamma=1 takes the previous aggregated shared layer
after each local training step (starting round two); private extractor and head
remain local. It is not full-model FedAvg. This is distinct from initializing
at 0 or 1 while continuing adaptive updates.
The shared-dimension study is an optional Phase Two extension of the binary
dimension study, not a reproduction of its historical results.
Validation-size is an optional new fixed-train/test study: keep the full
train and test sets unchanged and select a nested, deterministic,
class-preserving subset of the original validation rows using seed 42.
Nominal pool fractions 1/3 and 2/3 correspond approximately to 5% and 10%
of total rows versus 15%; rounding is per class and actual sample counts
are logged. Unused validation rows do not enter train or test.
The full suite includes 200 federation runs / 1200 client-level final rows.

## RunPod setup

Place the directory inside PFTL_2/phase_two. No datasets are included.
Use the six full **original mapped** CSVs (D1...D6 *_FedProto_mapped.csv).
The earlier transferred archives were incomplete; do not prepare a new split
from a truncated copy. In particular, Client 3 has had multiple data versions:
use exactly the same six CSVs as the current Experiment 1 comparison.

    cd ~/PFTL_2/phase_two/Phase2_PFTL_Studies
    export DATASET_DIR="$HOME/PFTL_2/datasets/phase_two_datasets"
    export SPLIT_DIR="$HOME/PFTL_2/phase_two/Experiment1/splits_fixed42"
    python -m pip install -r requirements.txt
    bash regenerate_proto.sh
    python fixed_protocol.py prepare
    python fixed_protocol.py verify

Use the existing GPU-enabled TensorFlow 2.16.2 environment (not the Mac's
virtual environment). The requirements do not replace the GPU drivers.
If the original split manifests already exist, prepare verifies rather than
overwrites them; never regenerate them from different source files.
If the project is installed elsewhere, adjust DATASET_DIR and SPLIT_DIR to
actual paths. Save results to a verified persistent filesystem via RESULTS_ROOT,
or copy them back before terminating the GPU.

## Launch

Dry run without allocating a GPU:

    python run_sweeps.py paper

Check the actual GPU with a two-round pilot (round two exercises the blend):

    python run_sweeps.py gamma-init --seed 123 --rounds 2 --tag smoke --execute

Run all manuscript sweeps (10 seeds, 20 rounds):

    bash run_paper_10_seeds.sh

Run the ablation and hyperparameters separately, using the same main tag:

    bash run_ablation.sh
    bash run_hyperparameters.sh

Or one suite/one setting:

    python run_sweeps.py epsilon --execute --resume
    python run_sweeps.py eta-tau --seed 123 --execute --resume
    python run_sweeps.py shared-dim --execute --resume
    python run_sweeps.py validation-size --execute --resume

The main tag is matched10. Each setting / seed has a fresh localhost CPU server,
all six GPU clients, distinct logs and parameter audits. Completed runs are
validated and skipped on resume. Incomplete runs are not overwritten; retain
their logs, move the incomplete run aside, or choose a new tag. Run only one
federation at a time on the rented A4000; memory and runtime are not benchmarked.
Use tmux to keep a batch alive when SSH disconnects.

## Results

    python collect_sweeps.py --study paper --tag matched10
    python collect_sweeps.py --study ablation --tag matched10
    python collect_sweeps.py --study hyperparameters --tag matched10

These files are written inside RESULTS_ROOT/matched10 (default
results_studies_fixed42/matched10), prefixed with the selected suite:
- seed_coverage.csv: missing, invalid, failed or completed settings/seeds.
- all_client_final_metrics.csv: test metrics, configuration, seed, accepted
  counts/rates, final gamma, sample counts, negative-candidate count and
  serialized payload bytes.
- gamma_gate_trajectories.csv: local and mixed validation Macro-F1, deltas,
  candidate selection, gamma per round.
- client_summary.csv: descriptive mean/std/count per client/setting.
- per_seed_client_means.csv and overall_seed_summary.csv: equal-client-weight
  diagnostic averages, with seed-level SD rather than pooling client-seed rows.
- paired_macro_f1_differences.csv and paired_macro_f1_summary.csv: matched
  per-client differences versus default, no significance claim; do not
  choose a winner based on post-hoc test scores.

Acceptance rate over all 20 rounds is supplied for Appendix F comparison;
the candidate-eligible rate uses 19 rounds (round 1 is a local bootstrap).
With gate disabled, candidate-selection rate is not safety-gate approval.
Negative candidate counts refer to validation candidate vs local Macro-F1,
not negative test transfer. Communication metrics record serialized
application payloads, not network wire bytes; observed downloads include
polling, unique aggregated downloads exclude bootstrap and duplicate pulls.
The private client classifier head and feature extractor remain private.

## Verification

Source scripts, shell scripts and launch plan were inspected. The synthetic
tests exercise all six mapped label schemas, fixed split, nested validation
subsets, parameter identity, gamma/gate logic, upload/download barrier coverage
and invalid configuration rejection. No actual dataset training or GPU runtime
test was possible in the editing workspace. Run the two-round pilot on your
GPU before the full campaign. No empirical results are bundled.
