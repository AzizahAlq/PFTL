#!/usr/bin/env python3
"""Sequential 30-seed launcher. One server and six clients per seed."""
import argparse
import csv
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
DEFAULT_SEEDS = [32, 123, 12, 999, 308, 5, 77, 45, 101, 190, 17, 42, 88, 202, 314, 512, 2468, 8088, 2026, 4096, 64, 1357, 321, 456, 567, 678, 9099, 1024, 2048, 3141]

def wait_port(port, proc, seconds=60):
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        if proc.poll() is not None:
            raise RuntimeError('Aggregator exited during startup')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1):
                return
        except OSError:
            time.sleep(0.3)
    raise TimeoutError('Aggregator did not open its port')

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    ap.add_argument('--dataset-dir', default='/Users/azizahalq/Desktop/PFTL/datasets/phase_one_datasets')
    ap.add_argument('--rounds', type=int, default=8)
    ap.add_argument('--port', type=int, default=50051)
    ap.add_argument('--timeout', type=int, default=14400, help='Maximum seconds per seed')
    ap.add_argument('--results-dir', default=str(ROOT / 'results_fixed_split_42'))
    ap.add_argument('--split-seed', type=int, default=42)
    args = ap.parse_args()
    if args.rounds < 1: ap.error('--rounds must be positive')
    if len(args.seeds) != len(set(args.seeds)): ap.error('Duplicate training seeds are not allowed')
    if args.split_seed != 42: ap.error('This fixed-split experiment requires --split-seed 42')
    output = Path(args.results_dir).resolve()
    if output == (ROOT / 'results_30seeds').resolve():
        ap.error('Refusing to overwrite original results_30seeds')
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'run_manifest.csv'
    if not manifest.exists():
        with manifest.open('w', newline='') as fh:
            csv.writer(fh).writerow(['seed','split_seed','status','seconds','detail'])
    failed = []
    for seed in args.seeds:
        seed_dir = output / f'seed_{seed}'
        if seed_dir.exists() and any(seed_dir.iterdir()):
            ap.error(f'Existing results for seed {seed} in {seed_dir}; refusing to overwrite')
        seed_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(FL_SEED=str(seed), SPLIT_SEED=str(args.split_seed), PYTHONHASHSEED=str(seed), FL_ROUNDS=str(args.rounds),
                   FL_DATA_DIR=args.dataset_dir, FL_LOG_DIR=str(seed_dir / 'logs'),
                   FL_SERVER_ADDRESS=f'localhost:{args.port}', PORT=str(args.port), NUM_CLIENTS='6')
        (seed_dir / 'logs').mkdir(exist_ok=True)
        handles = []; processes = []; started = time.monotonic()
        status, detail = 'FAILED', ''
        try:
            server_log = (seed_dir / 'aggregator.log').open('w')
            handles.append(server_log)
            server = subprocess.Popen([sys.executable, '-u', str(ROOT / 'aggregator_ptflCOM.py')],
                                      cwd=str(seed_dir), env=env, stdout=server_log, stderr=subprocess.STDOUT)
            processes.append(server)
            wait_port(args.port, server)
            clients = []
            for idx in range(1, 7):
                log = (seed_dir / f'client{idx}.log').open('w')
                handles.append(log)
                proc = subprocess.Popen([sys.executable, '-u', str(ROOT / f'client{idx}_FedAvg.py')],
                                        cwd=str(seed_dir), env=env, stdout=log, stderr=subprocess.STDOUT)
                processes.append(proc); clients.append(proc)
            while True:
                codes = [p.poll() for p in clients]
                if all(code == 0 for code in codes):
                    status, detail = 'SUCCESS', 'All six clients finished'
                    break
                if any(code is not None and code != 0 for code in codes):
                    detail = f'Client exit codes: {codes}'
                    break
                if server.poll() is not None:
                    detail = f'Aggregator exited: {server.returncode}'
                    break
                if time.monotonic() - started > args.timeout:
                    detail = 'Seed timeout'
                    break
                time.sleep(2)
        except Exception as exc:
            detail = str(exc)
        finally:
            for proc in reversed(processes): stop(proc)
            for fh in handles: fh.close()
        elapsed = round(time.monotonic() - started, 2)
        with manifest.open('a', newline='') as fh:
            csv.writer(fh).writerow([seed, args.split_seed, status, elapsed, detail])
        print(f'Seed {seed}: {status} ({elapsed}s) {detail}', flush=True)
        if status != 'SUCCESS':
            failed.append(seed)
            break  # fail fast; inspect logs before continuing
    if failed:
        sys.exit(f'Failed seeds: {failed}. Inspect per-seed logs.')

if __name__ == '__main__':
    main()
