#!/usr/bin/env python3
"""Evaluate property inference from TARGET client1's FINAL ROUND server-visible update.
Train on shadow seeds, evaluate on heldout seeds. One observation per FL run.
Small-sample exploratory evaluation; no independence across repeated record pools.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,roc_auc_score,confusion_matrix

def collect(base,method,gate,pool):
    rows=[]
    for prop,label in [('property_05',0),('property_15',1)]:
        for run in sorted((base/method/gate/prop/pool).glob('seed_*')):
            if not (run/'PASS').exists(): continue
            cfg=json.loads((run/'run_config.json').read_text())
            round_id=int(cfg['NUM_ROUNDS'])-1
            # Server uses SHA256 client ID in capture filenames.
            hid=hashlib.sha256(b'client1').hexdigest()[:16]
            p=run/'server'/'privacy_client_updates'/f'round_{round_id:03d}_client_{hid}.npz'
            if not p.exists(): raise FileNotFoundError(p)
            with np.load(p) as d:
                x=np.r_[d['kernel'].ravel(),d['bias'].ravel()].astype(float)
            rows.append((str(run),label,x))
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]); a=ap.parse_args()
    out=a.root/'analysis'/'property_inference_results.csv'; results=[]
    for method in ['01_mean','02_median','03_trimmed_mean']:
      for gate in ['gate_on','gate_off']:
        train=collect(a.root/'results',method,gate,'shadow')
        test=collect(a.root/'results',method,gate,'heldout')
        if len(train)!=40 or len(test)!=40 or len({r[1] for r in train})<2 or len({r[1] for r in test})<2:
            print('SKIP insufficient completed runs:',method,gate); continue
        xtr=np.stack([r[2] for r in train]); ytr=np.array([r[1] for r in train]); xte=np.stack([r[2] for r in test]); yte=np.array([r[1] for r in test])
        if xtr.shape[1]!=xte.shape[1]: raise ValueError('Feature dimension mismatch')
        model=LogisticRegression(max_iter=2000,random_state=123)
        model.fit(xtr,ytr); prob=model.predict_proba(xte)[:,1]; pred=(prob>=.5).astype(int)
        result=dict(aggregation=method,gate=gate,n_shadow=len(train),n_heldout=len(test),accuracy=float(accuracy_score(yte,pred)),auc=float(roc_auc_score(yte,prob)),tn=int(confusion_matrix(yte,pred,labels=[0,1])[0,0]),fp=int(confusion_matrix(yte,pred,labels=[0,1])[0,1]),fn=int(confusion_matrix(yte,pred,labels=[0,1])[1,0]),tp=int(confusion_matrix(yte,pred,labels=[0,1])[1,1]))
        results.append(result); print(result)
    if results:
      with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
      print('Saved:',out)
    else: print('No completed comparison yet.')
if __name__=='__main__': main()
