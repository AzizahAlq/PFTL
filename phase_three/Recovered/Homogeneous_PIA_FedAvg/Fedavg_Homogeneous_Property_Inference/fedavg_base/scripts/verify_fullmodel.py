#!/usr/bin/env python3
"""Verify nine-client, full-model FedAvg capture (not FedMIA attack scores)."""
import csv
import pathlib
import sys
import numpy as np

run = pathlib.Path(sys.argv[1])
rounds = int(sys.argv[2])
capture = run / "server" / "observed_client_updates"
expected = {(r, f"client{i}") for r in range(rounds) for i in range(1, 10)}
seen = set()
tensor_counts = set()
for file in capture.glob("round_*.npz"):
    with np.load(file, allow_pickle=False) as obj:
        r = int(obj["round"])
        client = str(obj["client_id"].item())
        key = (r, client)
        if key in seen:
            raise AssertionError(f"Duplicate {key}")
        seen.add(key)
        tensors = [k for k in obj.files if k.startswith("shared_tensor_")]
        tensor_counts.add(len(tensors))
        if len(tensors) <= 2:
            raise AssertionError(f"Not a complete CNN model: {file}")
        if any(not np.isfinite(obj[k]).all() for k in tensors):
            raise AssertionError(f"Nonfinite model tensor: {file}")
assert seen == expected, f"Missing={sorted(expected-seen)[:10]}, extra={sorted(seen-expected)[:10]}"
assert len(tensor_counts) == 1, f"Different tensor counts: {tensor_counts}"
with open(run / "server" / "server_agg_log.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == rounds, f"Expected {rounds} training rounds, got {len(rows)}"
print(f"PASS: {len(seen)} full-model client updates, {rounds} rounds, {tensor_counts.pop()} tensors per update")
