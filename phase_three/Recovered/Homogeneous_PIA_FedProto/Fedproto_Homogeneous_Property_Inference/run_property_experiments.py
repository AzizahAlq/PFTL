#!/usr/bin/env python3
"""Sequential nine-process FedProto property experiments."""
import argparse,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SEEDS=[64,256,321,456,567,678,789,1024,2048,3141]
def main():
 p=argparse.ArgumentParser()
 p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
 p.add_argument("--groups",nargs="+",choices=["shadow","heldout"],default=["shadow","heldout"])
 p.add_argument("--values",nargs="+",type=int,choices=[0,1],default=[0,1])
 p.add_argument("--rounds",type=int,default=50)
 p.add_argument("--port",type=int,default=int(os.getenv("PORT","50054")))
 p.add_argument("--target-client",type=int,choices=range(1,10),default=1)
 p.add_argument("--target-label",type=int,choices=range(8),default=2)
 p.add_argument("--split-seed",type=int,default=int(os.getenv("SPLIT_SEED","42")))
 p.add_argument("--sample-size",type=int,default=2000)
 p.add_argument("--aggregator",choices=["mean","median","trimmed_mean"],default="mean")
 a=p.parse_args()
 for group in a.groups:
  for value in a.values:
   for seed in a.seeds:
    env=os.environ.copy()
    env.update(SEED=str(seed),RUN_GROUP=group,PROPERTY_VALUE=str(value),
       NUM_ROUNDS=str(a.rounds),PORT=str(a.port),TARGET_CLIENT=str(a.target_client),TARGET_LABEL=str(a.target_label),
       SPLIT_SEED=str(a.split_seed),SAMPLE_SIZE=str(a.sample_size),AGGREGATOR=a.aggregator)
    print(f"FedProto seed={seed} group={group} property={value}",flush=True)
    subprocess.run(["bash",str(ROOT/"scripts/run_one.sh")],env=env,check=True)
if __name__=="__main__":main()
