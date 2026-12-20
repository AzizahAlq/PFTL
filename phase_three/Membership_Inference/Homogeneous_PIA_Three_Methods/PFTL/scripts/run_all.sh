#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for stage in 1 2 3 4 5 6; do bash "$ROOT/scripts/run_stage.sh" "$stage"; done
