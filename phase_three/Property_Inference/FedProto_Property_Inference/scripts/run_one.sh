#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"; SEED="${SEED:?}"; RUN_GROUP="${RUN_GROUP:?}"; PROPERTY_VALUE="${PROPERTY_VALUE:?}"
NUM_ROUNDS="${NUM_ROUNDS:-50}"; PORT="${PORT:-50054}"
[[ "$RUN_GROUP" == shadow || "$RUN_GROUP" == heldout ]] || exit 2
[[ "$PROPERTY_VALUE" == 0 || "$PROPERTY_VALUE" == 1 ]] || exit 2
if [[ "$PROPERTY_VALUE" == 0 ]]; then prop=property_05; else prop=property_15; fi
RUN_DIR="$ROOT/results/$prop/$RUN_GROUP/seed_$SEED"
if [[ -e "$RUN_DIR/PASS" ]]; then echo "SKIP: $RUN_DIR"; exit 0; fi
if [[ -e "$RUN_DIR" ]]; then echo "ERROR: incomplete run $RUN_DIR" >&2; exit 1; fi
mkdir -p "$RUN_DIR/server" "$RUN_DIR/process_logs" "$RUN_DIR/clients"
export SEED RUN_GROUP PROPERTY_VALUE NUM_ROUNDS DATA_SPLIT_SEED=123 PROPERTY_INFERENCE=1 IS_MALICIOUS=0 LABEL_FLIP_RATE=0 PYTHONHASHSEED="$SEED"
"$PYTHON" -c 'import json,os,sys;json.dump({k:os.environ[k] for k in ("SEED","RUN_GROUP","PROPERTY_VALUE","NUM_ROUNDS","DATA_SPLIT_SEED")},open(sys.argv[1],"w"))' "$RUN_DIR/run_config.json"
cd "$ROOT/code"
CLIENTS=(fedproto_client1_MLP.py fedproto_client2_CNN.py fedproto_client3_LSTM.py fedproto_client4_Transformer.py fedproto_client5_MLP.py fedproto_client6_CNN.py fedproto_client7_LSTM.py fedproto_client8_Transformer.py fedproto_client9_MLP.py)
ARCH=(mlp cnn lstm transformer mlp cnn lstm transformer mlp)
"$PYTHON" -m py_compile fedproto_Aggregator.py "${CLIENTS[@]}" privacy_property.py
pids=(); server_pid=''
cleanup(){ rc=$?; trap - EXIT INT TERM; for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done; [[ -z "$server_pid" ]] || kill "$server_pid" 2>/dev/null || :; for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || :; done; [[ -z "$server_pid" ]] || wait "$server_pid" 2>/dev/null || :; exit "$rc"; }
trap cleanup EXIT INT TERM
SERVER_ADDRESS="0.0.0.0:$PORT" OUT_DIR="$RUN_DIR/server" "$PYTHON" -u fedproto_Aggregator.py > "$RUN_DIR/process_logs/server.log" 2>&1 & server_pid=$!
ready=0
for ((t=0;t<90;t++)); do
 if ! kill -0 "$server_pid" 2>/dev/null; then tail -50 "$RUN_DIR/process_logs/server.log"; exit 1; fi
 if PORT="$PORT" "$PYTHON" -c 'import socket,os; s=socket.create_connection(("127.0.0.1",int(os.environ["PORT"])),timeout=.5);s.close()' >/dev/null 2>&1; then ready=1;break;fi
 sleep 1
done
[[ "$ready" == 1 ]] || { echo 'Server not ready' >&2; exit 1; }
for i in "${!CLIENTS[@]}"; do
 n=$((i+1)); mkdir -p "$RUN_DIR/clients/client${n}_${ARCH[i]}"
 SERVER_ADDRESS="127.0.0.1:$PORT" CLIENT_ID="client$n" OUT_DIR="$RUN_DIR/clients/client${n}_${ARCH[i]}" "$PYTHON" -u "${CLIENTS[i]}" > "$RUN_DIR/process_logs/client${n}.log" 2>&1 & pids+=("$!")
done
for i in "${!pids[@]}"; do
 n=$((i+1)); if ! wait "${pids[i]}"; then echo "FAILED client$n: $RUN_DIR/process_logs/client${n}.log" >&2; exit 1; fi
done
RUN_DIR="$RUN_DIR" "$PYTHON" -c 'import os,pathlib,json,numpy as np; r=pathlib.Path(os.environ["RUN_DIR"]);d=json.loads((r/"clients/client1_mlp/privacy_partition_client1.json").read_text());assert d["n_samples"]==2000; fs=sorted((r/"server/prototype_only_captures").glob("round_*_client1.npy"));assert len(fs)==int(os.environ["NUM_ROUNDS"]),(len(fs),os.environ["NUM_ROUNDS"]);assert all(np.load(p).shape==(10,8) and np.isfinite(np.load(p)).all() for p in fs)'
touch "$RUN_DIR/PASS"
echo "PASS $RUN_DIR"
