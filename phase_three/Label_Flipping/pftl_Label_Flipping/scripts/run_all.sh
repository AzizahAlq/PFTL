#!/usr/bin/env bash
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
mkdir -p "$ROOT/results" "$ROOT/logs" "$ROOT/analysis"
exec 9>"$ROOT/.label_flip_batch.lock"
flock -n 9 || { echo 'Another label-flipping batch is running'; exit 2; }
#read -ra SEEDS <<< "${SEEDS:-64 256 321 456 567 678 789 1024 2048 3141 32 123 12 999 308 5 77 45 101 190}"
read -ra SEEDS <<< "${SEEDS:-64 256 321 456 567 678 789 1024 2048 3141 }"
METHODS=(mean median trimmed_mean)
METHODS=(mean median trimmed_mean)
GATES=(on off)
MALICIOUS=(0 1 2 3)
PORT="${PORT:-50059}"
completed=0; skipped=0; blocked=0; failed=0
for seed in "${SEEDS[@]}"; do
 for method in "${METHODS[@]}"; do
  for gate in "${GATES[@]}"; do
   for malicious in "${MALICIOUS[@]}"; do
    if (( malicious == 0 )); then condition=clean; else condition="attack_${malicious}of9"; fi
    dir="$ROOT/results/$method/$condition/gate_$gate/seed_$seed"
    if [[ -f "$dir/PASS" ]]; then echo "SKIP $dir"; skipped=$((skipped+1)); continue; fi
    if [[ -e "$dir" ]]; then echo "BLOCKED incomplete $dir"; blocked=$((blocked+1)); continue; fi
    echo "RUN seed=$seed method=$method gate=$gate malicious=$malicious port=$PORT"
    if python -u "$ROOT/scripts/run_experiment5.py" --method "$method" --gate "$gate" --malicious "$malicious" --seed "$seed" --rounds 50 --port "$PORT"; then
      echo "PASS $dir"; completed=$((completed+1))
    else echo "FAIL $dir"; failed=$((failed+1)); fi
   done
  done
 done
done
echo "SUMMARY completed=$completed skipped=$skipped blocked=$blocked failed=$failed"
(( blocked == 0 && failed == 0 ))
