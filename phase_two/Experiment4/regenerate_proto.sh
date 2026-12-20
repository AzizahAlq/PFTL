#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for d in PFTL_exp4 Fedproto_exp4 FedGH_exp4 AlignFed_exp4; do
  (cd "$d" && python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. myproto.proto)
done
