
#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

STAGE="${1:?Usage: bash scripts/run_stage.sh 1..6}"

case "$STAGE" in
  1) method=mean;         gate=1; stage_dir=01_mean ;;
  2) method=mean;         gate=0; stage_dir=01_mean ;;
  3) method=median;       gate=1; stage_dir=02_median ;;
  4) method=median;       gate=0; stage_dir=02_median ;;
  5) method=trimmed_mean; gate=1; stage_dir=03_trimmed_mean ;;
  6) method=trimmed_mean; gate=0; stage_dir=03_trimmed_mean ;;
  *) echo "Stage must be 1..6" >&2; exit 2 ;;
esac

# Default: 20 unique training seeds.
DEFAULT_SEEDS="64 256 321 456 567 678 789 1024 2048 3141 32 123 12 999 308 5 77 45 101 190"

read -r -a seeds <<< "${SEEDS:-$DEFAULT_SEEDS}"

if [[ "$gate" == 1 ]]; then
  gate_dir="gate_on"
else
  gate_dir="gate_off"
fi

completed=0
failed=0
skipped=0

echo "=========================================="
echo "Experiment 5B - Stage $STAGE"
echo "Aggregation: $method"
echo "Gate: $gate_dir"
echo "Seeds: ${seeds[*]}"
echo "=========================================="

for seed in "${seeds[@]}"; do
  for group in shadow heldout; do
    for property in 0 1; do

      echo
      echo "Stage=$STAGE seed=$seed group=$group property=$property"

      # Let run_one.sh determine the authoritative
      # result directory and validate completion.
      #
      # Required run_one.sh behavior:
      #  - Skip valid completed runs (PASS).
      #  - Never overwrite incomplete runs.
      #  - Create PASS only after successful completion.

      if SEED="$seed" \
         RUN_GROUP="$group" \
         PROPERTY_VALUE="$property" \
         AGG_METHOD="$method" \
         GATE_ENABLED="$gate" \
         PYTHON="${PYTHON:-$(command -v python)}" \
         bash "$ROOT/scripts/run_one.sh"; then

        ((completed+=1))

      else
        echo "FAILED or INCOMPLETE: seed=$seed group=$group property=$property" >&2
        ((failed+=1))
      fi

    done
  done
done

echo
echo "=========================================="
echo "Stage $STAGE finished"
echo "Successful launcher returns: $completed"
echo "Failed/incomplete: $failed"
echo "Expected configurations: $((${#seeds[@]} * 4))"
echo "=========================================="

if (( failed > 0 )); then
  exit 1
fi
