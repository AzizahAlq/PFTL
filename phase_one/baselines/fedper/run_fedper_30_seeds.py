#!/usr/bin/env python3
"""Run six-client FedPer sequentially across 30 seeds."""
import argparse, csv, os, signal, socket, subprocess, sys, time
from pathlib import Path
from collect_fedper_results import SEEDS, collect
ROOT=Path(__file__).resolve().parent

def stop(p):
    if p.poll() is None:
        p.terminate()
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:p.kill();p.wait()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    ap.add_argument('--port',type=int,default=50054)
    ap.add_argument('--rounds',type=int,default=8)
    ap.add_argument('--dataset-dir',default='/Users/azizahalq/Desktop/PFTL/datasets/phase_one_datasets')
    ap.add_argument('--timeout',type=int,default=14400)
    ap.add_argument('--skip-completed',action='store_true')
    args=ap.parse_args()
    results=ROOT/'results_30seeds';results.mkdir(exist_ok=True)
    manifest=results/'run_manifest.csv'
    if not manifest.exists():
        with manifest.open('w',newline='') as f:csv.writer(f).writerow(['seed','status','seconds','detail'])
    for seed in args.seeds:
        folder=results/f'seed_{seed}';folder.mkdir(exist_ok=True)
        if args.skip_completed:
            import pandas as pd
            files=[folder/'logs'/'fedper_share_all_except_clf'/f'client{i}_metrics.csv' for i in range(1,7)]
            try:
                if all(any((r['phase']=='final') and int(r['round'])==args.rounds and int(r['seed'])==seed for _,r in pd.read_csv(f).iterrows()) for f in files):
                    print(f'Seed {seed}: SKIPPED (complete final metrics)');continue
            except (FileNotFoundError,KeyError,ValueError):pass
        env=os.environ.copy();env.update(FL_SEED=str(seed),FL_ROUNDS=str(args.rounds),FL_PORT=str(args.port),FL_SERVER=f'localhost:{args.port}',FL_DATA_DIR=args.dataset_dir,FL_LOG_DIR=str(folder/'logs'),PYTHONHASHSEED=str(seed))
        (folder/'logs').mkdir(exist_ok=True)
        processes=[];handles=[];start=time.monotonic();status='FAILED';detail=''
        try:
            log=(folder/'aggregator.log').open('w');handles.append(log)
            server=subprocess.Popen([sys.executable,'-u',str(ROOT/'aggregator_fedper_no_model.py')],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT);processes.append(server)
            for _ in range(120):
                if server.poll() is not None:raise RuntimeError(f'Aggregator exited with code {server.returncode}')
                try:
                    with socket.create_connection(('127.0.0.1',args.port),timeout=0.5):break
                except OSError:time.sleep(0.5)
            else:raise TimeoutError('Aggregator port not ready')
            clients=[]
            for i in range(1,7):
                log=(folder/f'client{i}.log').open('w');handles.append(log)
                p=subprocess.Popen([sys.executable,'-u',str(ROOT/f'client{i}_FedPer.py')],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT)
                processes.append(p);clients.append(p)
            while True:
                codes=[p.poll() for p in clients]
                if all(x==0 for x in codes):status='SUCCESS';detail='All six clients exited normally';break
                if any(x is not None and x!=0 for x in codes):detail=f'Client exit codes {codes}';break
                if server.poll() is not None:detail=f'Aggregator exited: {server.returncode}';break
                if time.monotonic()-start>args.timeout:detail='Timeout';break
                time.sleep(2)
        except Exception as exc:detail=str(exc)
        finally:
            for p in reversed(processes):stop(p)
            for f in handles:f.close()
        elapsed=round(time.monotonic()-start,2)
        with manifest.open('a',newline='') as f:csv.writer(f).writerow([seed,status,elapsed,detail])
        print(f'Seed {seed}: {status} ({elapsed}s) {detail}',flush=True)
        collect(results,ROOT/'fedper_all_30_seeds.csv',args.rounds)
        if status!='SUCCESS':raise SystemExit(f'Seed {seed} failed; inspect {folder}/client*.log')
    collect(results,ROOT/'fedper_all_30_seeds.csv',args.rounds)

if __name__=='__main__':main()
