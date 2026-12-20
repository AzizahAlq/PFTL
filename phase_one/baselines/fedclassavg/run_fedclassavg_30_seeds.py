#!/usr/bin/env python3
"""Sequential 30-seed FedClassAvg orchestration; 6 concurrent clients per seed."""
import argparse, os, subprocess, sys, time
from pathlib import Path
from collect_fedclassavg_results import SEEDS, collect
BASE=Path(__file__).resolve().parent

def run(seed, args):
    run_dir=BASE/'results_30seeds'/f'seed_{seed}'
    run_dir.mkdir(parents=True,exist_ok=True)
    (run_dir/'SUCCESS').unlink(missing_ok=True)
    env=os.environ.copy()
    env.update(FL_SEED=str(seed),FL_ROUNDS=str(args.rounds),FL_DATA_DIR=str(args.dataset_dir),FL_LOG_DIR=str(run_dir/'logs'),PORT=str(args.port),FL_SERVER=f'localhost:{args.port}',PYTHONUNBUFFERED='1')
    procs=[]; handles=[]; start=time.monotonic()
    try:
        for label,script in [('aggregator','aggregator_ptflCOM.py')]:
            h=(run_dir/f'{label}.log').open('w');handles.append(h)
            procs.append((label,subprocess.Popen([sys.executable,'-u',str(BASE/script)],cwd=BASE,env=env,stdout=h,stderr=subprocess.STDOUT)))
        time.sleep(3)
        if procs[0][1].poll() is not None: raise RuntimeError('Aggregator exited during startup')
        for i in range(1,7):
            label=f'client{i}'; h=(run_dir/f'{label}.log').open('w');handles.append(h)
            procs.append((label,subprocess.Popen([sys.executable,'-u',str(BASE/f'client{i}_FedclassAvg.py')],cwd=BASE,env=env,stdout=h,stderr=subprocess.STDOUT)))
        clients=procs[1:]
        while True:
            statuses=[p.poll() for _,p in clients]
            if any(c is not None and c!=0 for c in statuses): raise RuntimeError(f'Client exit codes: {statuses}')
            if all(c==0 for c in statuses): break
            if procs[0][1].poll() is not None: raise RuntimeError('Aggregator exited unexpectedly')
            if time.monotonic()-start>args.timeout: raise TimeoutError('Seed exceeded timeout')
            time.sleep(2)
        # validate final rows before marking complete
        for i in range(1,7):
            import pandas as pd
            fp=run_dir/'logs'/'fedclassavg_clf_only'/f'client{i}_metrics.csv'
            if not fp.exists(): raise RuntimeError(f'Missing metrics: {fp}')
            df=pd.read_csv(fp)
            if len(df[(df['phase']=='final') & (df['seed']==seed)])!=1: raise RuntimeError(f'Missing or duplicate final row for client{i}')
        (run_dir/'SUCCESS').write_text('All six clients completed with one final test result each\n')
        print(f'Seed {seed}: SUCCESS ({time.monotonic()-start:.1f}s)',flush=True)
        return True
    except Exception as e:
        print(f'Seed {seed}: FAILED ({time.monotonic()-start:.1f}s) {e}',flush=True)
        return False
    finally:
        for _,p in procs:
            if p.poll() is None: p.terminate()
        for _,p in procs:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for h in handles:h.close()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--dataset-dir',type=Path,default=Path('/Users/azizahalq/Desktop/PFTL/datasets/phase_one_datasets'))
    ap.add_argument('--rounds',type=int,default=8)
    ap.add_argument('--port',type=int,default=50052)
    ap.add_argument('--timeout',type=int,default=14400)
    ap.add_argument('--skip-completed',action='store_true')
    args=ap.parse_args()
    if not args.dataset_dir.is_dir():ap.error(f'Dataset directory does not exist: {args.dataset_dir}')
    failed=[]
    for seed in args.seeds:
        if args.skip_completed and (BASE/'results_30seeds'/f'seed_{seed}'/'SUCCESS').exists():continue
        if not run(seed,args):failed.append(seed)
        collect(BASE)
        if failed:break
    if failed:sys.exit(f'Failed seeds: {failed}. Inspect results_30seeds/seed_*/client*.log')
if __name__=='__main__':main()
