#!/usr/bin/env python3
"""Server-side capture audit. Does not mislabel update capture as completed MIA."""
from pathlib import Path
import csv
from PFTL.phase_three.Membership_Inference.FedAvg_FullModel_9Clients_COMPLETE.experiment_config import ROOT, RESULTS_NAME, SEED, FL_CLIENTS

def main():
    run = ROOT / "fedavg_base" / RESULTS_NAME / f"seed_{SEED}"
    capture = run / "server" / "observed_client_updates"
    if not capture.is_dir():
        raise SystemExit(f"Missing server update captures: {capture}. Run python run_fedavg.py first.")
    files = sorted(capture.glob("round_*_client*.npz"))
    if not files:
        raise SystemExit("No server-side updates captured.")
    rows = []
    import numpy as np
    for f in files:
        with np.load(f, allow_pickle=False) as a:
            rows.append((int(a["round"]), str(a["client_id"]), int(a["num_samples"]),
                         len([k for k in a.files if k.startswith("shared_tensor_")])))
    out = run / "server" / "server_update_capture_audit.csv"
    with out.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(("round", "client", "num_samples", "shared_tensor_count"))
        w.writerows(rows)
    observed = {client for _, client, _, _ in rows}
    expected = {f"client{i}" for i in FL_CLIENTS}
    print(f"Captured {len(rows)} server-visible updates from {len(observed)} clients")
    print("Expected clients:", sorted(expected))
    print("Observed clients:", sorted(observed))
    print("Audit saved:", out)
    print("IMPORTANT: These are server observations, not membership inference results.")
    print("To measure MIA ROC-AUC, implement a candidate-record scoring attack with")
    print("a strictly separated evaluation-only membership ground truth.")

if __name__ == "__main__":
    main()
