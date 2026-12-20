#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for method in PFTL_exp3 Fedproto_exp3 FedGH_exp3 AlignFed_exp3; do
  (cd "$method"; python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. myproto.proto)
done
