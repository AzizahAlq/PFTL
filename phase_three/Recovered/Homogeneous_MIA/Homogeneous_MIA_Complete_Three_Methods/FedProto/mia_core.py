"""Self-contained, common.py-free class-matched membership inference."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

SEEDS = [64,256,321,456,567,678,789,1024,2048,3141]

def save_predictions(path, member_probs, member_labels, nonmember_probs, nonmember_labels, *, metadata=None):
    """Call on the *trained* client with disjoint training/test predictions.
    Probabilities must be N x C in the same label order for both groups.
    """
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    m=np.asarray(member_probs,dtype=np.float64); n=np.asarray(nonmember_probs,dtype=np.float64)
    ym=np.asarray(member_labels,dtype=np.int64); yn=np.asarray(nonmember_labels,dtype=np.int64)
    for p,y,name in [(m,ym,'member'),(n,yn,'nonmember')]:
        if p.ndim!=2 or len(p)!=len(y) or len(p)==0: raise ValueError(f'Invalid {name} predictions')
        if not np.isfinite(p).all() or (p < -1e-8).any(): raise ValueError(f'Invalid {name} probabilities')
        if np.any(y<0) or np.any(y>=p.shape[1]): raise ValueError(f'Invalid {name} labels')
        if not np.allclose(p.sum(axis=1),1,atol=1e-3): raise ValueError(f'{name} values must be probabilities, not logits')
    if m.shape[1]!=n.shape[1]: raise ValueError('Class dimensions differ')
    np.savez_compressed(path, member_probs=m, member_labels=ym,
                        nonmember_probs=n, nonmember_labels=yn,
                        metadata=json.dumps(metadata or {}))

def class_matched_indices(ym,yn,limit,seed):
    rng=np.random.default_rng(seed)
    common=np.intersect1d(np.unique(ym),np.unique(yn))
    capacities={int(c):min(int(np.sum(ym==c)),int(np.sum(yn==c))) for c in common}
    if not capacities or sum(capacities.values())==0: raise ValueError('No common labels')
    # Deterministic round-robin class allocation, bounded by both pools.
    counts={c:0 for c in capacities}; remaining=min(limit,sum(capacities.values()))
    while remaining:
        progressed=False
        for c in sorted(capacities):
            if counts[c]<capacities[c] and remaining:
                counts[c]+=1; remaining-=1; progressed=True
        if not progressed: break
    a=[]; b=[]
    for c,k in counts.items():
        if k:
            a.extend(rng.choice(np.flatnonzero(ym==c),k,replace=False))
            b.extend(rng.choice(np.flatnonzero(yn==c),k,replace=False))
    return np.asarray(a,dtype=int),np.asarray(b,dtype=int)

def evaluate(path, seed, n_per_side=2000, bootstraps=500):
    with np.load(path,allow_pickle=False) as z:
        pm=z['member_probs']; pn=z['nonmember_probs']; ym=z['member_labels']; yn=z['nonmember_labels']
    a,b=class_matched_indices(ym,yn,n_per_side,seed)
    eps=1e-12
    sm=np.log(np.clip(pm[a,ym[a]],eps,1))
    sn=np.log(np.clip(pn[b,yn[b]],eps,1))
    labels=np.r_[np.ones(len(sm),dtype=int),np.zeros(len(sn),dtype=int)]
    scores=np.r_[sm,sn]
    auc=float(roc_auc_score(labels,scores)); fpr,tpr,_=roc_curve(labels,scores)
    rng=np.random.default_rng(seed+99991); boots=[]
    for _ in range(bootstraps):
        ia=rng.integers(0,len(sm),len(sm)); ib=rng.integers(0,len(sn),len(sn))+len(sm)
        take=np.r_[ia,ib]
        boots.append(float(roc_auc_score(labels[take],scores[take])))
    return dict(attack='A0_blackbox_loss',roc_auc=auc,ci95_low=float(np.percentile(boots,2.5)),
                ci95_high=float(np.percentile(boots,97.5)),
                tpr_at_1pct_fpr=float(np.max(tpr[fpr<=0.01])),
                tpr_at_5pct_fpr=float(np.max(tpr[fpr<=0.05])),
                attack_advantage=float(np.max(tpr-fpr)),
                n_member=len(sm),n_nonmember=len(sn))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-root',required=True,help='Contains method/seed_N/clientM.npz')
    p.add_argument('--output-dir',required=True)
    p.add_argument('--methods',nargs='+',default=['FedAvg','FedProto','PFTL'])
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--n-per-side',type=int,default=2000)
    args=p.parse_args(); root=Path(args.input_root); out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    rows=[];missing=[]
    for method in args.methods:
        for seed in args.seeds:
            for client in range(1,10):
                file=root/method/f'seed_{seed}'/f'client{client}.npz'
                if not file.is_file():missing.append(str(file));continue
                try:
                    r=evaluate(file,seed+client,args.n_per_side)
                    rows.append(dict(method=method,seed=seed,client=f'client{client}',**r))
                except Exception as exc:
                    missing.append(f'{file}: {exc}')
    if rows:
        with (out/'mia_all_clients.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        summaries=[]
        for method in args.methods:
            for client in range(1,10):
                subset=[r for r in rows if r['method']==method and r['client']==f'client{client}']
                if not subset:continue
                vals=np.asarray([r['roc_auc'] for r in subset]); summaries.append(dict(method=method,client=f'client{client}',n_seeds=len(vals),roc_auc_mean=float(vals.mean()),roc_auc_std=float(vals.std(ddof=1)) if len(vals)>1 else float('nan')))
        with (out/'mia_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    (out/'mia_missing_or_invalid.txt').write_text('\n'.join(missing)+'\n')
    print(f'Evaluated {len(rows)} method/seed/client files; missing or invalid {len(missing)}')
    if missing: raise SystemExit('INCOMPLETE: inspect mia_missing_or_invalid.txt')

if __name__=='__main__':main()
