#!/bin/bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SEED="${1:?Pass seed}"
RUN="$ROOT/results/seed_$SEED"
if [[ -e "$RUN/PASS" ]]; then echo "SKIP completed $RUN"; exit 0; fi
if [[ -e "$RUN/STARTED" ]]; then echo "REFUSE incomplete previous run $RUN" >&2; exit 2; fi
mkdir -p "$RUN/server"
touch "$RUN/STARTED"
export SEED NUM_ROUNDS="${NUM_ROUNDS:-50}" SPLIT_SEED="${SPLIT_SEED:-42}" DATA_SPLIT_SEED="${DATA_SPLIT_SEED:-42}"
export MIN_CLIENTS_TO_AGG=9
export MIA_ENABLED=1 PIA_ENABLED=0 PRIVACY_EVAL=0
PORT=$((50157 + ${SLURM_ARRAY_TASK_ID:-0}))
export PORT
export SERVER_ADDRESS="127.0.0.1:$PORT"
export OUT_DIR="$RUN/server"
python "$ROOT/code/fedavg_full_model_server.py" >"$RUN/server.log" 2>&1 &
server_pid=$!
pids=()
cleanup() {
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
sleep 5
if ! kill -0 "$server_pid" 2>/dev/null; then echo "Server exited"; tail -60 "$RUN/server.log"; exit 1; fi
for i in $(seq 1 9); do
  mkdir -p "$RUN/client$i"
  (
    export CLIENT_ID="client$i" OUT_DIR="$RUN/client$i"
    export CSV_PATH="$DATA_DIR/cic2017_client$(printf '%02d' "$i").csv"
    python "$ROOT/code/fedavg_client${i}_CNN.py"
  ) >"$RUN/client$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
if (( failed )); then echo "Client failure, inspect client logs" >&2; exit 1; fi
for i in $(seq 1 9); do
  test -s "$RUN/client$i/mia_predictions.npz" || { echo "Missing MIA client$i" >&2; exit 1; }
done
python - "$RUN" <<'PYTEST'
import sys,numpy as np
from pathlib import Path
p=Path(sys.argv[1])
for i in range(1,10):
 with np.load(p/f'client{i}'/'mia_predictions.npz',allow_pickle=False) as z:
  for k in ('member_probs','member_labels','nonmember_probs','nonmember_labels'):assert k in z
  assert len(z['member_labels']) and len(z['nonmember_labels'])
print('PASS 9 prediction exports')
PYTEST
# Verify all 9 clients recorded the requested number of training rounds.
python - "$RUN" "$NUM_ROUNDS" <<'PYROUNDS'
import sys
from pathlib import Path
import pandas as pd
p=Path(sys.argv[1]); expected=int(sys.argv[2])
for i in range(1,10):
    f=p/f'client{i}'/f'client{i}_fedavg_rounds.csv'
    if not f.is_file(): raise RuntimeError(f'Missing training rounds: {f}')
    rounds=pd.read_csv(f)['round'].tolist()
    if rounds != list(range(1,expected+1)):
        raise RuntimeError(f'Client {i}: unexpected rounds {rounds}')
print('PASS: all clients completed training rounds')
PYROUNDS
rm "$RUN/STARTED"
touch "$RUN/PASS"
echo "PASS $RUN"
