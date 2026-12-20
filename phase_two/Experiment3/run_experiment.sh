#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Called as: bash run_experiment.sh METHOD [--seed ... --tag ...]
bash run_local_30_seeds.sh "$@"
