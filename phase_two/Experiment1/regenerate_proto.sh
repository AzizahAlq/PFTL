#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for d in PFTL Static_PFTL FedProto AlignFed_Exp1/AlignFed; do
  ( cd "$d"; "${PYTHON:-python}" -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. myproto.proto )
done
