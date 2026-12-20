from pathlib import Path
import csv,sys,json,numpy as np
from mia_core import evaluate,SEEDS
root=Path(__file__).resolve().parent
rows=[];issues=[]
for seed in SEEDS:
    for cid in range(1,10):
        path=root/'results'/f'seed_{seed}'/f'client{cid}'/'mia_predictions.npz'
        if not path.is_file():issues.append(f'MISSING {path}');continue
        try: rows.append(dict(seed=seed,client=f'client{cid}',**evaluate(path,seed+cid)))
        except Exception as e: issues.append(f'INVALID {path}: {e}')
out=root/'analysis';out.mkdir(exist_ok=True)
if rows:
    with (out/'mia_all_seeds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for cid in range(1,10):
        vals=np.array([r['roc_auc'] for r in rows if r['client']==f'client{cid}'])
        if len(vals): summary.append(dict(client=f'client{cid}',n_seeds=len(vals),auc_mean=float(vals.mean()),auc_std=float(vals.std(ddof=1)) if len(vals)>1 else float('nan')))
    with (out/'mia_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
(out/'missing_or_invalid.txt').write_text('\n'.join(issues)+'\n')
print(f'Complete evaluations: {len(rows)}/90; issues: {len(issues)}')
if issues:sys.exit(1)
