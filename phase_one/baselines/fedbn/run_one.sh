#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
seed="${SEED:?SEED required}"
PORT="${PORT:?PORT required}"
MAX_SEED_SECONDS="${MAX_SEED_SECONDS:-14400}"
mkdir -p "logs/seed_$seed"
if command -v ss >/dev/null 2>&1 && ss -ltn "( sport = :$PORT )" 2>/dev/null | grep -q LISTEN; then
  echo "Port $PORT busy" >&2; exit 1
fi
pids=()
cleanup() {
  trap - EXIT INT TERM
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done
  wait 2>/dev/null || :
}
trap cleanup EXIT INT TERM
export SEED="$seed" PORT PYTHONUNBUFFERED=1
python -u aggregator.py >"logs/seed_$seed/server.log" 2>&1 & pids+=("$!")
sleep 3
if ! kill -0 "${pids[0]}" 2>/dev/null; then
  echo "Aggregator exited during startup; see server.log" >&2; exit 1
fi
for i in 1 2 3 4 5 6; do
  python -u "client$i.py" >"logs/seed_$seed/client$i.log" 2>&1 & pids+=("$!")
done
# Poll all clients; fail fast if any exits unsuccessfully, and time out stalled rounds.
declare -A finished=()
start=$SECONDS
while (( ${#finished[@]} < 6 )); do
  if (( SECONDS - start > MAX_SEED_SECONDS )); then
    echo "TIMEOUT seed=$seed after ${MAX_SEED_SECONDS}s" >&2; exit 1
  fi
  if ! kill -0 "${pids[0]}" 2>/dev/null; then
    echo "Aggregator exited unexpectedly; see server.log" >&2; exit 1
  fi
  for i in 1 2 3 4 5 6; do
    [[ -n "${finished[$i]:-}" ]] && continue
    pid="${pids[$i]}"
    if ! kill -0 "$pid" 2>/dev/null; then
      if wait "$pid"; then
        finished[$i]=1
        echo "client$i completed"
      else
        echo "FAILED seed=$seed client$i; see logs/seed_$seed/client$i.log" >&2
        exit 1
      fi
    fi
  done
  sleep 2
done
# Final validation: all client final CSVs must contain the seed.
python - "$seed" <<'PYVALID'
import pathlib, sys, pandas as pd
seed=int(sys.argv[1]); root=pathlib.Path('logs')
for i in range(1,7):
    candidates=list(root.rglob(f'client{i}_*30seeds_final.csv'))
    valid=False
    for f in candidates:
        try:
            if seed in set(pd.to_numeric(pd.read_csv(f)['seed'], errors='coerce').dropna().astype(int)):
                valid=True; break
        except (OSError, KeyError, ValueError): pass
    if not valid:
        raise SystemExit(f'Missing final seed={seed} results for client{i}')
PYVALID
touch "logs/seed_$seed/PASS"
echo "COMPLETED seed=$seed"
