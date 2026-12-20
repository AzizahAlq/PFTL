#!/usr/bin/env bash
# Usage: phase2-run 1|2|3|4|studies [verify|GPU-check|runner arguments]
#        phase2-run table4   (one command: reproduces the Experiment 4 table, PFTL vs FedProto,
#                             20 matched seeds, 30 rounds; runs on GPU if visible, otherwise CPU)
set -euo pipefail

die(){ echo "$*" >&2; exit 1; }
[[ $# -ge 1 ]] || die "Usage: phase2-run 1|2|3|4|studies [verify|gpu-check|runner args]"
experiment="$1"; shift
table4=0
if [[ "$experiment" == table4 ]]; then experiment=4; table4=1; fi
case "$experiment" in
  1|2|3|4) exp="Experiment$experiment"; runner=run_batch.py ;;
  studies) exp=Phase2_PFTL_Studies; runner=run_sweeps.py ;;
  *) die "Unknown experiment: $experiment" ;;
esac
case "$experiment" in
  1|studies) env_dir=/opt/venvs/exp1; ds=experment1_mapped; split=Experiment1/splits_recovered_fixed42; default=all ;;
  2|3) env_dir=/opt/venvs/aligned; ds=ton_iot_10_virtual_clients; split="$exp/splits_fixed42"; default=all ;;
  4) env_dir=/opt/venvs/aligned; ds=DISJOINT_ATTACK-LABEL_dataset_1000; split="$exp/splits_revised1000_fixed42"; default=all ;;
esac
[[ "$experiment" != studies ]] || default=paper
export PATH="$env_dir/bin:$PATH"
cd "/opt/PFTL_2/phase_two/$exp"
if [[ "${1:-}" == gpu-check ]]; then
  exec python -c 'import tensorflow as tf; assert tf.__version__ == "2.16.2"; assert tf.config.list_physical_devices("GPU"), "GPU not visible"; print(tf.__version__, tf.config.list_physical_devices("GPU"))'
fi
if [[ -z "${DATASET_DIR:-}" ]]; then
  if [[ -d "/data/phase_two_datasets/$ds" ]]; then DATASET_DIR="/data/phase_two_datasets/$ds";
  else DATASET_DIR="/data/$ds"; fi
fi
export DATASET_DIR
if [[ -z "${SPLIT_DIR:-}" ]]; then
  # Prefer mounted splits; fall back to the verified splits bundled in the image.
  if [[ -d "/splits/$split" ]]; then SPLIT_DIR="/splits/$split"; else SPLIT_DIR="/opt/PFTL_2/phase_two/$split"; fi
fi
export SPLIT_DIR
export RESULTS_ROOT="${RESULTS_ROOT:-/results/$exp}"
unset ALLOW_CPU_FULL ALLOW_CPU_SMOKE
[[ -d "$DATASET_DIR" ]] || die "Missing dataset directory: $DATASET_DIR"
[[ -d "$SPLIT_DIR" ]] || die "Missing verified fixed splits: $SPLIT_DIR"
mkdir -p "$RESULTS_ROOT"
# Reuse existing splits; never create substitute splits silently.
python fixed_protocol.py verify
if [[ "${1:-}" == verify ]]; then exit 0; fi
if [[ "$table4" == 1 ]]; then
  seeds="32 123 12 999 308 5 77 45 101 190 17 42 88 202 314 512 777 888 2026 4096"
  if ! python -c 'import tensorflow as tf, sys; sys.exit(0 if tf.config.list_physical_devices("GPU") else 1)'; then
    echo "No GPU visible: running on CPU (about 2-3 hours on a 10-core machine)." >&2
    export PFTL_ALLOW_CPU=1
  fi
  for m in PFTL FedProto; do
    # shellcheck disable=SC2086
    python run_batch.py "$m" --seed $seeds --rounds 30 --tag paper_exp4 --execute --resume
  done
  exec python make_table_exp4.py --tag paper_exp4
fi
python -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "GPU not visible"'
if [[ $# -eq 0 ]]; then
  exec python "$runner" "$default" --execute --resume
fi
exec python "$runner" "$@"
