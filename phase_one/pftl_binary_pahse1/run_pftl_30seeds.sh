#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
exec python -u run_all_pftl_30_seeds.py "$@"
