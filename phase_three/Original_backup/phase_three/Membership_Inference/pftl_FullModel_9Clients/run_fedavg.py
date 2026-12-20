#!/usr/bin/env python3
"""Run nine-client FedAvg. Edit experiment_config.py, not shell variables."""
import os
import subprocess
import sys
from PFTL.phase_three.Membership_Inference.pftl_FullModel_9Clients.experiment_config import ROOT, DATA_DIR, FL_CLIENTS, SEED, ROUNDS, PORT, MAX_SECONDS, RESULTS_NAME, MIA_N_PER_SIDE, csv_path

def main():
    assert FL_CLIENTS == tuple(range(1, 10)), "All nine clients must participate."
    for i in FL_CLIENTS:
        if not csv_path(i).is_file():
            raise FileNotFoundError(csv_path(i))
    env = os.environ.copy()
    env.update(
        METHOD="FedAvg", GATE_ENABLED="0", RESULTS_DIR=RESULTS_NAME,
        SEED=str(SEED), ROUNDS=str(ROUNDS), PORT=str(PORT),
        MAX_SECONDS=str(MAX_SECONDS), DATA_DIR=str(DATA_DIR),
        MIN_CLIENTS_TO_AGG="9", MIA_N_PER_SIDE=str(MIA_N_PER_SIDE),
        PY=sys.executable,
    )
    # Existing FL modules communicate their per-process identity using env internally.
    # Users do not need to set any environment variables or command-line options.
    subprocess.run(["bash", str(ROOT/"fedavg_base/scripts/run_one.sh")],
                   cwd=ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
