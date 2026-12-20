#!/usr/bin/env python3
"""Launch 9-client FedAvg property-controlled runs, sequentially."""
import argparse, os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEEDS=[64,256,321,456,567,678,789,1024,2048,3141]
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--property-label",default="DDoS",help="Exact attack label in dataset_manifest.json")
 p.add_argument("--target-client",default="client1",choices=[f"client{i}" for i in range(1,10)])
 p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
 p.add_argument("--groups",nargs="+",choices=["shadow","heldout"],default=["shadow","heldout"])
 p.add_argument("--values",nargs="+",type=int,choices=[0,1],default=[0,1])
 p.add_argument("--rounds",type=int,default=30)
 p.add_argument("--port",type=int,default=50168)
 p.add_argument("--sample-size",type=int,default=2000)
 args=p.parse_args()
 if args.sample_size < 1:
  p.error("--sample-size must be positive")
 subprocess.run([sys.executable,str(ROOT/"prepare_dataset.py")],check=True)
 import json
 manifest=json.loads((ROOT/"dataset_manifest.json").read_text())
 if args.property_label not in manifest["class_names"]:
  p.error(f"Property label {args.property_label!r} absent; available: {manifest['class_names']}")
 # For the high-prevalence condition each half-pool must contain enough records.
 import math
 target=manifest["clients"][args.target_client]["classes"]
 n_label=int(target.get(args.property_label,0))
 # Full-CSV count is only an upper bound; verify feasibility on the training partition.
 if n_label < 2*round(args.sample_size*0.15):
  p.error(f"Insufficient {args.property_label} records in full target CSV ({n_label})")

 for group in args.groups:
  for value in args.values:
   for seed in args.seeds:
    name=f"property_runs/{args.target_client}/{group}/prevalence_{5 if value == 0 else 15:02d}pct"
    env=os.environ.copy()
    env.update(SEED=str(seed),SPLIT_SEED=os.getenv("SPLIT_SEED","42"),ROUNDS=str(args.rounds),
       NUM_ROUNDS=str(args.rounds),PORT=str(args.port),RESULTS_DIR=name,
       PIA_ENABLED="1",PIA_TARGET_CLIENT=args.target_client,
       PIA_PROPERTY_LABEL=args.property_label,PIA_GROUP=group,
       PIA_VALUE=str(value),PIA_SAMPLE_SIZE=str(args.sample_size),
       CLASS_MAPPING_PATH=str(ROOT/"dataset_manifest.json"))
    print(f"RUN {name} seed={seed}",flush=True)
    subprocess.run(["bash",str(ROOT/"fedavg_base/scripts/run_one.sh")],env=env,check=True)
if __name__=="__main__":main()
