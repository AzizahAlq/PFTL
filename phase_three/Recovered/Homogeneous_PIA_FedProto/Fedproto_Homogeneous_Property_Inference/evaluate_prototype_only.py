#!/usr/bin/env python3
"""Prototype-value-only PIA; excludes all count_* fields and class-presence indicators."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
ROOT=Path(__file__).resolve().parent

def vector(run,client,nrounds,classes=8,dim=8):
    v=[]
    for rnd in range(1,nrounds+1):
        path=run/'server'/'observed_client_prototypes'/f'round_{rnd:03d}_client{client}.npz'
        if not path.is_file(): raise FileNotFoundError(str(path))
        with np.load(path,allow_pickle=False) as z:
            for c in range(classes):
                key=f'proto_{c}'
                if key not in z:
                    # Reject rather than expose label absence as a covert count signal.
                    raise ValueError(f'Missing prototype {key}: {path}')
                arr=np.asarray(z[key],dtype=float).ravel()
                if arr.size!=dim or not np.isfinite(arr).all():
                    raise ValueError(f'Unexpected prototype {key} shape/values: {path}')
                v.extend(arr.tolist())
    return v

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--target-client',type=int,choices=range(1,10),default=1)
    p.add_argument('--target-label',type=int,choices=range(8),default=2)
    p.add_argument('--windows',nargs='+',type=int,default=[5,10,20,50])
    p.add_argument('--bootstrap',type=int,default=5000)
    a=p.parse_args()
    # Legacy client1 label2 path; new labels stored separately.
    base=a.root/'property_runs'/f'client{a.target_client}'
    if a.target_label!=2:
        base=a.root/'property_runs'/f'client{a.target_client}'/f'label_{a.target_label}'
    out=a.root/'property_analysis'/'prototype_only'/f'client{a.target_client}'/f'label_{a.target_label}'
    out.mkdir(parents=True,exist_ok=True)
    summary=[]
    for n in a.windows:
        rows=[]; excluded=[]
        for group in ('shadow','heldout'):
            for y,prev in ((0,5),(1,15)):
                for run in sorted((base/group/f'prevalence_{prev:02d}pct').glob('seed_*')):
                    if not (run/'PASS').exists():
                        excluded.append({'run':str(run),'reason':'no PASS'});continue
                    try: x=vector(run,a.target_client,n)
                    except (ValueError,FileNotFoundError) as e:
                        excluded.append({'run':str(run),'reason':str(e)});continue
                    rows.append({'group':group,'property':y,'seed':int(run.name.split('_')[-1]),'run':str(run),'x':x})
        train=[r for r in rows if r['group']=='shadow'];test=[r for r in rows if r['group']=='heldout']
        if {r['property'] for r in train}!={0,1} or {r['property'] for r in test}!={0,1}:
            print(f'Window {n}: insufficient completed runs; skipped');continue
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000,class_weight='balanced',random_state=42))
        clf.fit(np.array([r['x'] for r in train]),[r['property'] for r in train])
        probs=clf.predict_proba(np.array([r['x'] for r in test]))[:,1]
        y=np.array([r['property'] for r in test]);pred=(probs>=.5).astype(int)
        auc=float(roc_auc_score(y,probs));acc=float(accuracy_score(y,pred))
        rng=np.random.default_rng(42); idx0=np.flatnonzero(y==0);idx1=np.flatnonzero(y==1)
        bs=[]
        for _ in range(a.bootstrap):
            idx=np.concatenate([rng.choice(idx0,len(idx0),replace=True),rng.choice(idx1,len(idx1),replace=True)])
            bs.append(roc_auc_score(y[idx],probs[idx]))
        lo,hi=np.percentile(bs,[2.5,97.5]) if bs else (float('nan'),float('nan'))
        item={'rounds':n,'auc':auc,'ci_lower':float(lo),'ci_upper':float(hi),'accuracy':acc,'n_shadow':len(train),'n_heldout':len(test),'excluded':len(excluded),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}
        summary.append(item)
        with (out/f'predictions_rounds_{n}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['group','property','seed','run','probability','prediction']);w.writeheader()
            for r,prob,pr in zip(test,probs,pred):w.writerow({k:r[k] for k in ('group','property','seed','run')}|{'probability':float(prob),'prediction':int(pr)})
        (out/f'exclusions_rounds_{n}.json').write_text(json.dumps(excluded,indent=2))
        print(f'Rounds {n}: AUC={auc:.3f} CI=[{lo:.3f},{hi:.3f}] accuracy={acc:.3f} shadow={len(train)} heldout={len(test)} excluded={len(excluded)}')
    (out/'summary.json').write_text(json.dumps({'attack':'prototype_values_only','note':'Class counts and presence indicators excluded; missing prototypes cause run exclusion. Bootstrap conditional on trained attacker.','results':summary},indent=2))
    print('Saved:',out)
if __name__=='__main__':main()
