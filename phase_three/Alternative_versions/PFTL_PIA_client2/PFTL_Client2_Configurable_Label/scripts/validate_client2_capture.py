#!/usr/bin/env python3
"""Verify one complete Client 2 run before writing PASS."""
import argparse, csv, hashlib, sys
from pathlib import Path
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
p.add_argument('--rounds', type=int, default=50)
p.add_argument('--client', default='client2')
a = p.parse_args()
h = hashlib.sha256(a.client.encode()).hexdigest()[:16]
d = a.run / 'server' / 'privacy_client_updates'
errors=[]
for r in range(a.rounds):
    f=d/f'round_{r:03d}_client_{h}.npz'
    if not f.is_file():
        errors.append(f'missing {f.name}')
        continue
    try:
        with np.load(f, allow_pickle=False) as z:
            k=np.asarray(z['kernel']); b=np.asarray(z['bias'])
            assert str(z['client_id'].item())==a.client and int(z['round'].item())==r
            assert k.ndim==2 and b.ndim==1 and k.shape[1]==b.shape[0]
            assert np.isfinite(k).all() and np.isfinite(b).all()
    except Exception as exc:
        errors.append(f'{f.name}: {exc}')
agg=a.run/'server'/'server_agg_log.csv'
if not agg.is_file(): errors.append('missing server_agg_log.csv')
else:
    with agg.open(newline='') as fh: rows=list(csv.DictReader(fh))
    try:
        completed={int(x['server_round_after_agg']) for x in rows}
        if not set(range(1,a.rounds+1)).issubset(completed):
            errors.append('missing completed server aggregation rounds')
    except Exception as exc: errors.append(f'invalid aggregation log: {exc}')
manifest=list(a.run.rglob(f'privacy_partition_{a.client}.json'))
if not manifest: errors.append('missing property partition manifest')
if errors:
    print('INVALID RUN:',a.run, 'errors:',len(errors), file=sys.stderr)
    for e in errors[:8]: print(' -',e,file=sys.stderr)
    sys.exit(1)
print(f'VALID: {a.run} ({a.rounds} rounds, client={a.client})')
