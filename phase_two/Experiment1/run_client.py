#!/usr/bin/env python3
"""Compatibility entry point: use run_batch for actual federated execution."""
import argparse, subprocess, sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("method",choices=["Standalone","PFTL","Static_PFTL","FedProto"])
p.add_argument("--client",type=int,choices=range(1,7),required=True)
p.add_argument("--seed",type=int,required=True)
p.add_argument("--execute",action="store_true")
a=p.parse_args()
if a.method!="Standalone" and a.execute:p.error("Use run_batch.py METHOD --seed SEED --execute to start server and six concurrent clients")
cmd=[sys.executable,str(Path(__file__).resolve().parent/"run_batch.py"),a.method,"--seed",str(a.seed)]
if a.method=="Standalone":cmd+=["--clients",str(a.client)]
if a.execute:cmd+=["--execute"]
sys.exit(subprocess.call(cmd))
