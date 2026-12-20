#!/usr/bin/env python3
"""Run PFTL seeds with one aggregator and six clients; validate final test results."""
import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
DEFAULT_SEEDS = [
    32, 123, 12, 999, 308, 5, 77, 45, 101, 190,
    17, 42, 88, 202, 314, 512, 12031, 2468, 2026, 4096,
    64, 8088, 321, 456, 567, 678, 9099, 1024, 2048, 3141
]
SPLIT_SEED = 42
FINAL_FIELDS = ['seed','client','dataset','method','round','accuracy','precision_macro','recall_macro','f1_macro','precision_weighted','recall_weighted','f1_weighted','precision_binary','recall_binary','f1_binary','tn','fp','fn','tp','bytes_sent','bytes_recv','train_time_sec']
MEASURES = ['accuracy','precision_macro','recall_macro','f1_macro','precision_weighted','recall_weighted','f1_weighted','precision_binary','recall_binary','f1_binary','bytes_sent','bytes_recv','train_time_sec']


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f'{key} is not finite')
    return value


def positive_metric(row, preferred, alternative):
    for key in (preferred, alternative):
        if row.get(key) not in (None, ''):
            return number(row, key)
    raise ValueError(f'Missing both {preferred} and {alternative}')


def seed_results(root, seed):
    """Return six validated final records, or None if any client is incomplete/invalid."""
    records = []
    for i in range(1, 7):
        client = f'client{i}'
        folder = root / f'seed_{seed}' / client
        try:
            metrics = read_csv(folder / f'{client}_metrics.csv')
            finals = [r for r in metrics if r.get('phase', '').strip().lower() == 'final' and str(r.get('seed')) == str(seed)]
            if len(finals) != 1:
                return None
            m = finals[0]
            if int(number(m, 'round')) != 8 or m.get('client') != client:
                return None
            if not m.get('dataset') or not m.get('method'):
                return None
            comm = [r for r in read_csv(folder / f'{client}_comm.csv') if str(r.get('seed')) == str(seed)]
            if len(comm) != 8:
                return None
            # Enforce one communication record per round if a round field is logged.
            if all(r.get('round') not in (None, '') for r in comm):
                rounds = [int(number(r, 'round')) for r in comm]
                if len(set(rounds)) != 8:
                    return None
            def total(k):
                return sum(number(r, k) for r in comm)
            def training_time():
                if not all(r.get('train_time_sec') not in (None, '') for r in comm):
                    return ''  # legacy Client 2 logs did not measure training time
                return round(total('train_time_sec'), 6)
            tn, fp, fn, tp = [int(number(m, k)) for k in ('tn', 'fp', 'fn', 'tp')]
            if min(tn, fp, fn, tp) < 0:
                return None
            n = tn + fp + fn + tp
            if n == 0:
                return None
            accuracy = number(m, 'acc')
            if abs(accuracy - (tn + tp) / n) > 0.001:
                return None
            binary = [positive_metric(m, a, b) for a, b in (('prec_bin','prec1'), ('rec_bin','rec1'), ('f1_bin','f11'))]
            expected = [tp / (tp + fp) if tp + fp else 0.0,
                        tp / (tp + fn) if tp + fn else 0.0,
                        2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0]
            if any(abs(a - b) > 0.001 for a, b in zip(binary, expected)):
                return None
            other = {k: number(m, source) for k, source in (
                ('precision_macro','prec_macro'), ('recall_macro','rec_macro'), ('f1_macro','f1_macro'),
                ('precision_weighted','prec_weighted'), ('recall_weighted','rec_weighted'), ('f1_weighted','f1_weighted'))}
            if not all(0 <= v <= 1 for v in [accuracy, *binary, *other.values()]):
                return None
            sent, recv, train = total('bytes_sent'), total('bytes_recv'), training_time()
            if min(sent, recv) < 0 or (train != '' and train < 0):
                return None
            records.append(dict(seed=seed, client=client, dataset=m['dataset'], method=m['method'],
                round=8, accuracy=accuracy, **other, precision_binary=binary[0],
                recall_binary=binary[1], f1_binary=binary[2], tn=tn, fp=fp, fn=fn, tp=tp,
                bytes_sent=int(sent), bytes_recv=int(recv), train_time_sec=train))
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None
    return records


def diagnose(root, seeds):
    for seed in seeds:
        print(f"\nSEED {seed}")
        for i in range(1, 7):
            client = f'client{i}'
            folder = root / f'seed_{seed}' / client
            try:
                metrics = read_csv(folder / f'{client}_metrics.csv')
                finals = [r for r in metrics if r.get('phase', '').strip().lower() == 'final' and r.get('seed') == str(seed)]
                comm = [r for r in read_csv(folder / f'{client}_comm.csv') if r.get('seed') == str(seed)]
                problems = []
                if len(finals) != 1:
                    problems.append(f'final rows={len(finals)} (expected 1)')
                else:
                    m = finals[0]
                    if int(number(m, 'round')) != 8: problems.append('final round != 8')
                    for key in ('acc','prec_macro','rec_macro','f1_macro','prec_weighted','rec_weighted','f1_weighted','tn','fp','fn','tp'):
                        number(m, key)
                    for a,b in (('prec_bin','prec1'),('rec_bin','rec1'),('f1_bin','f11')):
                        positive_metric(m,a,b)
                    tn,fp,fn,tp = (int(number(m,k)) for k in ('tn','fp','fn','tp'))
                    if tn+fp+fn+tp and abs(number(m,'acc')-(tn+tp)/(tn+fp+fn+tp))>0.001:
                        problems.append('accuracy/confusion mismatch')
                if len(comm) != 8: problems.append(f'comm rows={len(comm)} (expected 8)')
                else:
                    rounds = [int(number(r,'round')) for r in comm]
                    if sorted(rounds) != list(range(8)): problems.append(f'comm rounds={rounds}')
                    for r in comm:
                        number(r,'bytes_sent'); number(r,'bytes_recv')
                    if any('train_time_sec' not in r for r in comm):
                        problems.append('legacy: train_time_sec unavailable (accepted; output blank)')
                print(f"  {client}: " + ('; '.join(problems) if problems else 'OK'))
            except Exception as exc:
                print(f"  {client}: ERROR {type(exc).__name__}: {exc}")

def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(root, seeds):
    records, status = [], []
    for seed in seeds:
        rr = seed_results(root, seed)
        status.append({'seed': seed, 'status': 'complete' if rr else 'incomplete',
                       'clients_with_final': len(rr) if rr else 0})
        if rr:
            records.extend(rr)
    write_csv(root / 'all_clients_final_test_30seeds.csv', records, FINAL_FIELDS)
    write_csv(root / 'seed_completion_status.csv', status, ['seed','status','clients_with_final'])
    fields = ['client','dataset','n_seeds'] + [f'{k}_{stat}' for k in MEASURES for stat in ('mean','std')]
    summaries = []
    for i in range(1, 7):
        cr = [r for r in records if r['client'] == f'client{i}']
        if not cr:
            continue
        row = {'client': f'client{i}', 'dataset': cr[0]['dataset'], 'n_seeds': len(cr)}
        for k in MEASURES:
            vals = [float(r[k]) for r in cr if r[k] not in (None, '')]
            row[f'{k}_mean'] = round(statistics.mean(vals), 6) if vals else ''
            row[f'{k}_std'] = round(statistics.stdev(vals), 6) if len(vals) > 1 else (0 if vals else '')
        summaries.append(row)
    write_csv(root / 'summary_by_client_mean_std.csv', summaries, fields)
    return len(records) // 6


def port_free():
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1', 50051)) != 0


def stop(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def launch(script, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as handle:
        return subprocess.Popen([sys.executable, '-u', str(BASE / script)], cwd=BASE,
                                env=env, stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True)


def run_seed(root, seed, timeout):
    if not port_free():
        raise RuntimeError('Port 50051 is already in use; stop the other aggregator first')
    folder = root / f'seed_{seed}'
    if folder.exists():
        archive = root / 'incomplete_archives' / f'seed_{seed}_{time.time_ns()}'
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(archive))
    folder.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(SEED=str(seed), SPLIT_SEED=str(SPLIT_SEED),
               PFTL_RESULTS_DIR=str(root), PYTHONUNBUFFERED='1')
    server = launch('aggregator_ptflCOM.py', folder / 'aggregator' / 'server.log', env)
    clients = []
    try:
        time.sleep(3)
        if server.poll() is not None:
            raise RuntimeError('Aggregator exited during startup; see aggregator/server.log')
        for i in range(1, 7):
            client = f'client{i}'
            clients.append(launch(f'{client}_PFTL.py', folder / client / 'run.log', env))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            codes = [p.poll() for p in clients]
            if server.poll() is not None:
                raise RuntimeError('Aggregator exited unexpectedly')
            if any(code is not None and code != 0 for code in codes):
                raise RuntimeError(f'Client failure exit codes: {codes}')
            if all(code == 0 for code in codes):
                if seed_results(root, seed) is None:
                    raise RuntimeError('Clients exited but final CSV validation failed; run --diagnose --seeds ' + str(seed))
                return True
            time.sleep(3)
        raise TimeoutError(f'Seed {seed} exceeded {timeout} seconds')
    finally:
        for proc in clients:
            stop(proc)
        stop(server)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument('--timeout-seconds', type=int, default=14400)
    parser.add_argument('--results-dir', type=Path, default=None,
                        help='Override PFTL_RESULTS_DIR for this run')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--diagnose', action='store_true', help='Inspect saved seed logs without running training')
    parser.add_argument('--fail-fast', action='store_true', help='Stop after first failed seed')
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Duplicate seeds')
    root = (args.results_dir or Path(os.environ.get(
        'PFTL_RESULTS_DIR', str(BASE / 'results_fixed_split_42' / 'output')))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.diagnose:
        diagnose(root, args.seeds)
        return
    if args.summary_only:
        print(f'Completed seeds: {summarize(root, args.seeds)}/{len(args.seeds)}', flush=True)
        return
    for idx, seed in enumerate(args.seeds, 1):
        if seed_results(root, seed) is not None:
            print(f'[{idx}/{len(args.seeds)}] SKIP completed seed {seed}', flush=True)
        else:
            print(f'[{idx}/{len(args.seeds)}] START seed {seed}', flush=True)
            try:
                run_seed(root, seed, args.timeout_seconds)
                print(f'[{idx}/{len(args.seeds)}] COMPLETE seed {seed}', flush=True)
            except Exception as exc:
                print(f'[{idx}/{len(args.seeds)}] FAILED seed {seed}: {exc}', file=sys.stderr, flush=True)
                (root / f'seed_{seed}' / 'failure.txt').write_text(f'{type(exc).__name__}: {exc}\n')
                if args.fail_fast:
                    count = summarize(root, args.seeds)
                    print(f'Validated completed seeds: {count}/{len(args.seeds)}', flush=True)
                    raise SystemExit(1)
        count = summarize(root, args.seeds)
        print(f'Validated completed seeds: {count}/{len(args.seeds)}', flush=True)
    print(f'Final CSVs: {root}', flush=True)

if __name__ == '__main__':
    main()
