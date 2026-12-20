#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-python}" "$DIR/run_batch.py" Static_PFTL --seed "${1:-123}" "${@:2}"
