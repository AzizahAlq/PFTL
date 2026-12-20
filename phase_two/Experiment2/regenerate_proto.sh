#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for method in PFTL Fedproto; do
  (cd "$method"; python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. myproto.proto)
done
