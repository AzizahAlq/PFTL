
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-64}"
METHOD="${METHOD:-mean}"
GATE="${GATE:-on}"
MALICIOUS="${MALICIOUS:-0}"
ROUNDS="${ROUNDS:-50}"
PORT="${PORT:-50059}"

if (( MALICIOUS == 0 )); then
    CONDITION="clean"
else
    CONDITION="attack_${MALICIOUS}of9"
fi

RUN="$ROOT/results/$METHOD/$CONDITION/gate_$GATE/seed_$SEED"

echo "========================================"
echo "PFTL LABEL-FLIPPING EXPERIMENT"
echo "========================================"
echo "Seed:        $SEED"
echo "Aggregation: $METHOD"
echo "Gate:        $GATE"
echo "Malicious:   $MALICIOUS"
echo "Rounds:      $ROUNDS"
echo "Port:        $PORT"
echo "Output:      $RUN"
echo "========================================"

if [[ -f "$RUN/PASS" ]]; then
    echo "Already completed: $RUN"
    exit 0
fi

if [[ -e "$RUN" ]]; then
    echo "ERROR: Existing incomplete directory:"
    echo "$RUN"
    echo "Inspect and move it before rerunning."
    exit 2
fi

exec python -u "$ROOT/scripts/run_experiment5.py" \
    --method "$METHOD" \
    --gate "$GATE" \
    --malicious "$MALICIOUS" \
    --seed "$SEED" \
    --rounds "$ROUNDS" \
    --port "$PORT"
