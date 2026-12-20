#!/usr/bin/env python3
"""Validate provenance and dimensions of real per-round attack observations."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('npz');p.add_argument('--clients',type=int,default=9)
a=p.parse_args()
z=np.load(a.npz,allow_pickle=False)
for name in ('loss_measurements','cosine_measurements'):
 if name not in z:raise SystemExit(f'MISSING {name}')
 x=z[name]
 if x.ndim!=3 or x.shape[1]!=a.clients or not np.isfinite(x).all():
  raise SystemExit(f'INVALID {name}: {x.shape}')
 if x.shape[0]<2:raise SystemExit('FedMIA requires multiple observed rounds')
print(json.dumps({k:list(z[k].shape) for k in z.files},indent=2))
