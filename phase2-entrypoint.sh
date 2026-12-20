#!/usr/bin/env bash
# Usage: phase2-run 1|2|3|4|studies [verify|GPU-check|runner arguments]
set -euo pipefail

die(){ echo "$*" >&2; exit 1; }
[[ $# -ge 1 ]] || die "Usage: phase2-run 1|2|3|4|studies [verify|gpu-check|runner args]"
experiment="$1"; shift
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
export SPLIT_DIR="${SPLIT_DIR:-/splits/$split}"
export RESULTS_ROOT="${RESULTS_ROOT:-/results/$exp}"
unset ALLOW_CPU_FULL ALLOW_CPU_SMOKE
[[ -d "$DATASET_DIR" ]] || die "Missing dataset directory: $DATASET_DIR"
[[ -d "$SPLIT_DIR" ]] || die "Missing verified fixed splits: $SPLIT_DIR"
mkdir -p "$RESULTS_ROOT"
# Reuse existing splits; never create substitute splits silently.
python fixed_protocol.py verify
if [[ "${1:-}" == verify ]]; then exit 0; fi
python -c 'import tensorflow as tf; assert tf.config.list_physical_devices("GPU"), "GPU not visible"'
if [[ $# -eq 0 ]]; then
  exec python "$runner" "$default" --execute --resume
fi
exec python "$runner" "$@"
