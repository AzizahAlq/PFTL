#!/usr/bin/env python3
"""Export FedAvg checkpoint predictions then run held-out-client prediction MIA."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(ROOT/"attacks/export_fedavg_predictions.py"),*sys.argv[1:]],cwd=ROOT,check=True)
subprocess.run([sys.executable,str(ROOT/"run_plato_server_mia.py")],cwd=ROOT,check=True)
