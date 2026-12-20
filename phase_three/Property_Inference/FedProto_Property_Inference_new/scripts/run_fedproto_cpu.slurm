
#!/bin/bash
#SBATCH --job-name=FedProto_PIA_CPU
#SBATCH --partition=compute
#SBATCH --qos=compute
#SBATCH --nodelist=issnode8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FedProto_Property_Inference_new/slurm_logs/%x_%j.out
#SBATCH --error=/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FedProto_Property_Inference_new/slurm_logs/%x_%j.err

set -Eeuo pipefail

ROOT="/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FedProto_Property_Inference_new"
VENV="/nfs/aalqahtani/venv314"

unset PYTHONHOME PYTHONPATH

export PATH="$VENV/bin:$PATH"
export PYTHON="$VENV/bin/python3.14"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

# CPU-only execution
export CUDA_VISIBLE_DEVICES=-1

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export TF_NUM_INTRAOP_THREADS=1

export NUM_ROUNDS=50
export DATA_SPLIT_SEED=123
export PORT=50054
export AGG_METHOD=mean
export GATE_ENABLED=1

# Verify the exact environment before starting experiments
echo "NODE: $(hostname)"
echo "PYTHON: $PYTHON"

"$PYTHON" -c "
import sys
import tensorflow as tf
print('Python:', sys.version)
print('TensorFlow:', tf.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))
assert not tf.config.list_physical_devices('GPU')
"
set -Eeuo pipefail
ROOT="/nfs/aalqahtani/PFTL/phase_three/Property_Inference/FedProto_Property_Inference_new"
VENV=/nfs/aalqahtani/venv
unset PYTHONHOME PYTHONPATH
source "$VENV/bin/activate"
export PYTHON="$VENV/bin/python" PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTEROP_THREADS=1 TF_NUM_INTRAOP_THREADS=1
export NUM_ROUNDS=50 DATA_SPLIT_SEED=123 PORT=50054
export AGG_METHOD=mean GATE_ENABLED=1
SEEDS=(64 256 321 456 567 678 789 1024 2048 3141 32 123 12 999 308 5 77 45 101 190)
CLIENTS=(fedproto_client1_MLP.py fedproto_client2_CNN.py fedproto_client3_LSTM.py fedproto_client4_Transformer.py fedproto_client5_MLP.py fedproto_client6_CNN.py fedproto_client7_LSTM.py fedproto_client8_Transformer.py fedproto_client9_MLP.py)
ARCH=(mlp cnn lstm transformer mlp cnn lstm transformer mlp)
cd "$ROOT/code"
for f in fedproto_Aggregator.py privacy_property.py "${CLIENTS[@]}"; do
  [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
"$PYTHON" -m py_compile fedproto_Aggregator.py "${CLIENTS[@]}" privacy_property.py
"$PYTHON" - <<'PYCHECK'
import tensorflow as tf
print('TensorFlow:', tf.__version__)
print('Visible GPUs:', tf.config.list_physical_devices('GPU'))
assert not tf.config.list_physical_devices('GPU'), 'Expected CPU-only execution'
PYCHECK
server_pid=''
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
  if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; fi
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  if [[ -n "$server_pid" ]]; then wait "$server_pid" 2>/dev/null || true; fi
  pids=(); server_pid=''
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
run_one() {
  local seed="$1" group="$2" property="$3" prop_dir RUN_DIR
  if [[ "$property" == 0 ]]; then prop_dir=property_05; else prop_dir=property_15; fi
  RUN_DIR="$ROOT/results/$prop_dir/$group/seed_$seed"
  if [[ -f "$RUN_DIR/PASS" ]]; then echo "SKIP $RUN_DIR"; return 0; fi
  if [[ -e "$RUN_DIR" ]]; then echo "INCOMPLETE: $RUN_DIR (preserved)" >&2; return 1; fi
  mkdir -p "$RUN_DIR/server" "$RUN_DIR/process_logs" "$RUN_DIR/clients"
  export SEED="$seed" RUN_GROUP="$group" PROPERTY_VALUE="$property" PYTHONHASHSEED="$seed"
  export PROPERTY_INFERENCE=1 IS_MALICIOUS=0 LABEL_FLIP_RATE=0
  RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYCONF'
import json, os
from pathlib import Path
keys=('SEED','RUN_GROUP','PROPERTY_VALUE','NUM_ROUNDS','DATA_SPLIT_SEED','AGG_METHOD','GATE_ENABLED')
Path(os.environ['RUN_DIR'],'run_config.json').write_text(json.dumps({k:os.environ[k] for k in keys}|{'target_client':'client1','device':'CPU'},indent=2))
PYCONF
  local pid n i ready=0 rc=0
  pids=(); server_pid=''
  SERVER_ADDRESS="0.0.0.0:$PORT" OUT_DIR="$RUN_DIR/server" "$PYTHON" -u fedproto_Aggregator.py > "$RUN_DIR/process_logs/server.log" 2>&1 &
  server_pid=$!
  for ((i=0;i<90;i++)); do
    if ! kill -0 "$server_pid" 2>/dev/null; then echo 'Aggregator exited' >&2; tail -40 "$RUN_DIR/process_logs/server.log" >&2; rc=1; break; fi
    if "$PYTHON" - "$PORT" <<'PYCHECKPORT'
import socket,sys
try:
    with socket.create_connection(('127.0.0.1',int(sys.argv[1])),timeout=.5): pass
except OSError: raise SystemExit(1)
PYCHECKPORT
    then ready=1; break; fi
    sleep 1
  done
  if ((ready==0)); then rc=1; fi
  if ((rc==0)); then
    for i in "${!CLIENTS[@]}"; do
      n=$((i+1))
      mkdir -p "$RUN_DIR/clients/client${n}_${ARCH[i]}"
      SERVER_ADDRESS="127.0.0.1:$PORT" CLIENT_ID="client$n" OUT_DIR="$RUN_DIR/clients/client${n}_${ARCH[i]}" "$PYTHON" -u "${CLIENTS[i]}" > "$RUN_DIR/process_logs/client${n}.log" 2>&1 &
      pids+=("$!")
    done
    for i in "${!pids[@]}"; do
      n=$((i+1))
      if ! wait "${pids[i]}"; then echo "FAILED client$n: $RUN_DIR/process_logs/client${n}.log" >&2; rc=1; break; fi
    done
  fi
  cleanup
  ((rc==0)) || return 1
  RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYMETRICS'
import csv, os
from pathlib import Path
root = Path(os.environ['RUN_DIR'])
arch = {1:'mlp',2:'cnn',3:'lstm',4:'transformer',5:'mlp',6:'cnn',7:'lstm',8:'transformer',9:'mlp'}
rows = []
required = ('seed', 'accuracy', 'macro_precision', 'macro_recall', 'macro_f1')
for number, architecture in arch.items():
    client = f'client{number}'
    path = root / 'clients' / f'{client}_{architecture}' / f'{client}_final_test_results.csv'
    if not path.is_file():
        raise RuntimeError(f'Missing final test metrics: {path}')
    with path.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    matching = [r for r in records if str(r.get('seed')) == os.environ['SEED']]
    if len(matching) != 1:
        raise RuntimeError(f'Expected one final test row for {client}, seed={os.environ["SEED"]}; got {len(matching)}: {path}')
    row = matching[0]
    for field in required:
        if not row.get(field):
            raise RuntimeError(f'Missing {field} in {path}')
    rows.append({'method':'FedProto', 'group':os.environ['RUN_GROUP'],
                 'property_value':os.environ['PROPERTY_VALUE'], 'client_id':client,
                 'architecture':architecture, **row})
columns = list(dict.fromkeys(key for row in rows for key in row))
output = root / 'all_clients_final_metrics.csv'
temporary = output.with_suffix('.tmp')
with temporary.open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
temporary.replace(output)
print(f'Validated {len(rows)} clients; final test metrics saved to {output}')
PYMETRICS
  touch "$RUN_DIR/PASS"
  echo "PASS $RUN_DIR"
}
for seed in "${SEEDS[@]}"; do
  echo "===== START SEED $seed ====="
  for group in shadow heldout; do
    for property in 0 1; do
      echo "===== seed=$seed group=$group property=$property ====="
      run_one "$seed" "$group" "$property" || exit 1
    done
  done
  echo "===== COMPLETE SEED $seed ====="
done
echo 'ALL 80 RUNS COMPLETED OR SKIPPED AS PASSED'
