#!/usr/bin/env python3
import argparse, csv, os, subprocess, sys, time
from pathlib import Path
from collect_fedrep_results import SEEDS, METHOD, collect
ROOT=Path(__file__).resolve().parent
CLIENTS=[ROOT/f'client{i}_FedRep.py' for i in range(1,7)]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    p.add_argument('--port',type=int,default=50055)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--skip-completed',action='store_true')
    args=p.parse_args()
    if not (1<=args.port<=65535):p.error('invalid port')
    for path in CLIENTS+[ROOT/'aggregator_fedREP.py']:
        if not path.exists():p.error(f'missing {path}')
    manifest=ROOT/'run_manifest.csv'
    if not manifest.exists():
        with manifest.open('w',newline='') as f:csv.writer(f).writerow(['seed','status','elapsed_sec','details'])
    for seed in args.seeds:
        logroot=ROOT/'results_30seeds'/f'seed_{seed}'
        final_files=[logroot/'logs'/METHOD/f'client{i}_metrics.csv' for i in range(1,7)]
        if args.skip_completed and all(f.exists() and any(line.split(',')[6]=='final' and line.split(',')[5]==str(args.rounds) for line in f.read_text().splitlines()[1:]) for f in final_files):
            print(f'Seed {seed}: already complete');continue
        logroot.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy();env.update(FL_SEED=str(seed),FL_ROUNDS=str(args.rounds),FL_LOG_DIR=str(logroot/'logs'),FL_SERVER=f'localhost:{args.port}',PORT=str(args.port),NUM_CLIENTS='6',PYTHONUNBUFFERED='1')
        processes=[];files=[];start=time.monotonic();status='FAILED';detail=''
        try:
            def launch(script,filename):
                handle=(logroot/filename).open('w');files.append(handle)
                proc=subprocess.Popen([sys.executable,str(script)],cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True)
                processes.append(proc);return proc
            server=launch(ROOT/'aggregator_fedREP.py','aggregator.log')
            time.sleep(2)
            if server.poll() is not None:raise RuntimeError('aggregator exited early')
            clients=[launch(path,f'client{i}.log') for i,path in enumerate(CLIENTS,1)]
            for proc in clients:
                remaining=args.timeout-(time.monotonic()-start)
                if remaining<=0:raise TimeoutError('seed timeout')
                proc.wait(timeout=remaining)
                if proc.returncode!=0:raise RuntimeError(f'client process {clients.index(proc)+1} exited {proc.returncode}')
            for path in final_files:
                if not path.exists():raise RuntimeError(f'missing metrics: {path}')
                import pandas as pd
                df=pd.read_csv(path)
                if len(df[(df.phase=='final')&(df['round']==args.rounds)])!=1:raise RuntimeError(f'incomplete final: {path}')
            status='SUCCESS';detail='all clients final round verified'
        except Exception as exc:
            detail=str(exc)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes:
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            for handle in files:handle.close()
        with manifest.open('a',newline='') as f:csv.writer(f).writerow([seed,status,round(time.monotonic()-start,2),detail])
        print(f'Seed {seed}: {status} — {detail}',flush=True)
        collect(args.rounds)
        if status!='SUCCESS':
            print('Check seed logs before proceeding.');break
if __name__=='__main__':main()
