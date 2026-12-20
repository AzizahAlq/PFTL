#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CODE="$ROOT/code"; PYTHON="${PYTHON:-python}"
SEED="${SEED:?Set SEED}"; RUN_GROUP="${RUN_GROUP:?Set RUN_GROUP}"; PROPERTY_VALUE="${PROPERTY_VALUE:?Set PROPERTY_VALUE}"
AGG_METHOD="${AGG_METHOD:-mean}"; GATE_ENABLED="${GATE_ENABLED:-1}"; NUM_ROUNDS="${NUM_ROUNDS:-50}"
DATA_SPLIT_SEED="${DATA_SPLIT_SEED:-123}"; PORT="${PORT:-50051}"
[[ "$RUN_GROUP" == shadow || "$RUN_GROUP" == heldout ]] || exit 2
[[ "$PROPERTY_VALUE" == 0 || "$PROPERTY_VALUE" == 1 ]] || exit 2
[[ "$AGG_METHOD" == mean || "$AGG_METHOD" == median || "$AGG_METHOD" == trimmed_mean ]] || exit 2
[[ "$GATE_ENABLED" == 0 || "$GATE_ENABLED" == 1 ]] || exit 2
[[ "$NUM_ROUNDS" =~ ^[1-9][0-9]*$ ]] || exit 2
case "$AGG_METHOD" in mean) method_dir=01_mean;; median) method_dir=02_median;; trimmed_mean) method_dir=03_trimmed_mean;; esac
if [[ "$GATE_ENABLED" == 1 ]]; then gate_dir=gate_on; else gate_dir=gate_off; fi
if [[ "$PROPERTY_VALUE" == 0 ]]; then prop_dir=property_05; else prop_dir=property_15; fi
RUN_DIR="$ROOT/results/$method_dir/$gate_dir/$prop_dir/$RUN_GROUP/seed_$SEED"
if [[ -e "$RUN_DIR/PASS" ]]; then echo "SKIP: $RUN_DIR"; exit 0; fi
if [[ -e "$RUN_DIR" ]]; then echo "ERROR: Existing incomplete run: $RUN_DIR" >&2; exit 1; fi
mkdir -p "$RUN_DIR/server" "$RUN_DIR/process_logs" "$RUN_DIR/clients"
cd "$CODE"
CLIENTS=(pftl_client1_MLP.py pftl_client2_CNN.py pftl_client3_LSTM.py pftl_client4_Transformer.py pftl_client5_MLP.py pftl_client6_CNN.py pftl_client7_LSTM.py pftl_client8_Transformer.py pftl_client9_MLP.py)
ARCH=(mlp cnn lstm transformer mlp cnn lstm transformer mlp)
"$PYTHON" -m py_compile PFTL_Aggregator.py "${CLIENTS[@]}" privacy_property.py
export EXP5_ROOT="$ROOT" SEED DATA_SPLIT_SEED NUM_ROUNDS AGG_METHOD GATE_ENABLED RUN_GROUP PROPERTY_VALUE
export MIN_CLIENTS_TO_AGG=9 TRIM_COUNT=1 PRIVACY_EVAL=1
export IS_MALICIOUS=0 ATTACK_CONDITION=clean ATTACK_FRACTION=0 LABEL_FLIP_RATE=0
export PYTHONHASHSEED="$SEED"
# For each run the property is applied only to client1; all 9 clients participate.
"$PYTHON" - "$RUN_DIR" <<'PYCONF'
import json,os,sys
keys=('SEED','DATA_SPLIT_SEED','NUM_ROUNDS','AGG_METHOD','GATE_ENABLED','RUN_GROUP','PROPERTY_VALUE','PRIVACY_EVAL')
with open(sys.argv[1]+'/run_config.json','w') as f: json.dump({k:os.environ[k] for k in keys}|{'target_client':'client1'},f,indent=2)
PYCONF
pids=(); server_pid=''
cleanup(){ rc=$?; trap - EXIT INT TERM; for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done; [[ -z "$server_pid" ]] || kill "$server_pid" 2>/dev/null || :; for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || :; done; [[ -z "$server_pid" ]] || wait "$server_pid" 2>/dev/null || :; exit "$rc"; }
trap cleanup EXIT INT TERM
SERVER_ADDRESS="0.0.0.0:$PORT" OUT_DIR="$RUN_DIR/server" "$PYTHON" -u PFTL_Aggregator.py > "$RUN_DIR/process_logs/server.log" 2>&1 & server_pid=$!
ready=0
for ((t=0;t<90;t++)); do
  if ! kill -0 "$server_pid" 2>/dev/null; then echo 'ERROR: server exited' >&2; tail -40 "$RUN_DIR/process_logs/server.log"; exit 1; fi
  if PORT="$PORT" "$PYTHON" - <<'PYCHECK'
import socket,os
try:
 with socket.create_connection(('127.0.0.1',int(os.environ['PORT'])),timeout=.5): pass
except OSError: raise SystemExit(1)
PYCHECK
  then ready=1; break; fi
  sleep 1
done
[[ "$ready" == 1 ]] || { echo 'Server not ready' >&2; exit 1; }
for i in "${!CLIENTS[@]}"; do
 n=$((i+1)); mkdir -p "$RUN_DIR/clients/client${n}_${ARCH[i]}"
 SERVER_ADDRESS="127.0.0.1:$PORT" CLIENT_ID="client$n" OUT_DIR="$RUN_DIR/clients/client${n}_${ARCH[i]}" \
 "$PYTHON" -u "${CLIENTS[i]}" > "$RUN_DIR/process_logs/client${n}.log" 2>&1 & pids+=("$!")
done
# Wait for each client; if a client fails, cleanup terminates other processes.
for i in "${!pids[@]}"; do
 n=$((i+1))
 if ! wait "${pids[i]}"; then echo "ERROR: client$n failed; see $RUN_DIR/process_logs/client${n}.log" >&2; exit 1; fi
 echo "client$n finished"
done
RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYVERIFY'
import csv,os,pathlib
r=pathlib.Path(os.environ['RUN_DIR']); expected=int(os.environ['NUM_ROUNDS'])
for n,arch in enumerate(('mlp','cnn','lstm','transformer','mlp','cnn','lstm','transformer','mlp'),1):
 p=r/'clients'/f'client{n}_{arch}'/f'client{n}_pftl_final_metrics.csv'
 if not p.is_file() or not p.stat().st_size: raise SystemExit(f'Missing {p}')
p=r/'server'/'server_agg_log.csv'
with p.open(newline='') as f: rows=list(csv.DictReader(f))
rounds=[int(x['server_round_after_agg']) for x in rows]
if rounds!=list(range(1,expected+1)): raise SystemExit(f'Unexpected rounds: {rounds}')
if any(int(x['num_clients_used'])!=9 for x in rows): raise SystemExit('Aggregation did not use 9 clients')
p=r/'clients'/'client1_mlp'/'privacy_partition_client1.json'
if not p.exists(): raise SystemExit('Target property partition missing')
payloads=list((r/'server'/'privacy_client_updates').glob('*.npz'))
if len(payloads)!=expected*9: raise SystemExit(f'Expected {expected*9} update captures, got {len(payloads)}')
print('PASS: 9 clients, rounds, target property, and server update captures')
PYVERIFY
# Collect the nine clients' final TEST metrics into one CSV.
RUN_DIR="$RUN_DIR" "$PYTHON" - <<'PYMETRICS'
import csv, os
from pathlib import Path
r=Path(os.environ['RUN_DIR'])
arch=('mlp','cnn','lstm','transformer','mlp','cnn','lstm','transformer','mlp')
rows=[]
for n,a in enumerate(arch,1):
    client=f'client{n}'
    path=r/'clients'/f'{client}_{a}'/f'{client}_pftl_final_metrics.csv'
    with path.open(newline='') as f:
        data=list(csv.DictReader(f))
    if len(data)!=1:
        raise RuntimeError(f'Expected one final test row in {path}, got {len(data)}')
    row=data[0]
    required=('test_accuracy','test_macro_precision','test_macro_recall','test_macro_f1')
    if any(not row.get(k) for k in required):
        raise RuntimeError(f'Missing final test fields in {path}: {list(row)}')
    rows.append({'method':'PFTL','seed':os.environ['SEED'],
                 'group':os.environ['RUN_GROUP'],
                 'property_value':os.environ['PROPERTY_VALUE'],
                 'client_id':client,'architecture':a,**row})
cols=list(dict.fromkeys(k for row in rows for k in row))
p=r/'all_clients_final_metrics.csv'
with p.with_suffix('.tmp').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)
p.with_suffix('.tmp').replace(p)
print(f'Validated {len(rows)} client final test results: {p}')
PYMETRICS
touch "$RUN_DIR/PASS"
echo "PASS $RUN_DIR"
