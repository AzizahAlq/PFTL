#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,roc_auc_score,confusion_matrix

def collect(root,group):
    rows=[]
    for label,prop in [(0,"property_05"),(1,"property_15")]:
        for run in sorted((root/"results"/prop/group).glob("seed_*")):
            if not (run/"PASS").exists(): continue
            cfg=json.loads((run/"run_config.json").read_text())
            p=run/"server"/"prototype_only_captures"/f"round_{int(cfg['NUM_ROUNDS'])-1:03d}_client1.npy"
            if not p.exists(): raise FileNotFoundError(p)
            x=np.load(p,allow_pickle=False)
            if x.shape!=(10,8) or not np.isfinite(x).all(): raise ValueError(f"Bad prototype matrix: {p}")
            rows.append((str(run),label,x.ravel()))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=ap.parse_args()
    tr=collect(a.root,'shadow');te=collect(a.root,'heldout')
    if len(tr)!=40 or len(te)!=40 or len({r[1] for r in tr})<2 or len({r[1] for r in te})<2:
        raise SystemExit(f"Insufficient complete runs: shadow={len(tr)} heldout={len(te)}")
    xtr=np.stack([r[2] for r in tr]);ytr=np.array([r[1] for r in tr]);xte=np.stack([r[2] for r in te]);yte=np.array([r[1] for r in te])
    model=LogisticRegression(max_iter=2000,random_state=123)
    model.fit(xtr,ytr);prob=model.predict_proba(xte)[:,1];pred=(prob>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(yte,pred,labels=[0,1]).ravel()
    result=dict(method='FedProto',attacker_view='prototype_only',round='final',n_shadow=len(tr),n_heldout=len(te),accuracy=float(accuracy_score(yte,pred)),roc_auc=float(roc_auc_score(yte,prob)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    dest=a.root/'analysis'/'property_inference_results.csv'
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result.keys());w.writeheader();w.writerow(result)
    print(json.dumps(result,indent=2));print('Saved',dest)
if __name__=='__main__': main()
