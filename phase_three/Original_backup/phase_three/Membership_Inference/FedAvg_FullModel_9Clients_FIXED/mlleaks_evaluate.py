#!/usr/bin/env python3
"""Evaluate existing FedAvg prediction bundles with ML-Leaks attacks.

A1 and A2 are run ONLY when independently generated prediction bundles are supplied.
A3 always runs. This script does not train shadow/source models.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, roc_curve)

def load(path):
    with np.load(path, allow_pickle=False) as data:
        m = np.asarray(data["member_probs"], dtype=np.float64)
        n = np.asarray(data["nonmember_probs"], dtype=np.float64)
    if m.ndim != 2 or n.ndim != 2 or m.shape[1] != n.shape[1] or min(len(m), len(n)) < 2:
        raise ValueError(f"Invalid member/nonmember arrays in {path}")
    for p in (m,n):
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-3):
            raise ValueError(f"Invalid class probabilities in {path}")
    return m,n

def xy(m,n,top):
    def features(a):
        return np.sort(a,axis=1)[:,::-1][:,:min(top,a.shape[1])]
    return np.vstack((features(m),features(n))), np.r_[np.ones(len(m),dtype=int),np.zeros(len(n),dtype=int)]

def score_metrics(y,score,threshold=.5):
    fpr,tpr,_=roc_curve(y,score)
    pred=(score>=threshold).astype(int)
    prec,rec,f1,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    return dict(roc_auc=float(roc_auc_score(y,score)),attack_accuracy=float(accuracy_score(y,pred)),
                precision=float(prec),recall=float(rec),f1=float(f1),
                tpr_at_1pct_fpr=float(tpr[fpr<=.01].max()),
                tpr_at_5pct_fpr=float(tpr[fpr<=.05].max()),
                advantage=float((tpr-fpr).max()),
                n_members=int(y.sum()),n_nonmembers=int((y==0).sum()),
                confusion_matrix=json.dumps(confusion_matrix(y,pred,labels=[0,1]).tolist()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--target',required=True)
    ap.add_argument('--shadow',help='Independent shadow model prediction NPZ, for Adversary 1')
    ap.add_argument('--transfer',help='Independent source model prediction NPZ, for Adversary 2')
    ap.add_argument('--client',default='client1')
    ap.add_argument('--seed',type=int,default=64)
    ap.add_argument('--method',default='FedAvg')
    ap.add_argument('--top',type=int,default=3)
    ap.add_argument('--output',default='results/mlleaks')
    a=ap.parse_args()
    if a.top<1: ap.error('--top must be >= 1')
    tm,tn=load(a.target);tx,ty=xy(tm,tn,a.top)
    rows=[]
    for name,source in [('adversary1_shadow',a.shadow),('adversary2_transfer',a.transfer)]:
        if not source:continue
        if Path(source).resolve()==Path(a.target).resolve():
            raise ValueError(f"{name}: source cannot be target itself")
        sm,sn=load(source)
        sx,sy=xy(sm,sn,a.top)
        if sx.shape[1]!=tx.shape[1]:raise ValueError(f"{name}: feature dimension mismatch")
        clf=LogisticRegression(max_iter=2000,random_state=a.seed)
        clf.fit(sx,sy)
        score=clf.predict_proba(tx)[:,1]
        rows.append(dict(method=a.method,client=a.client,seed=a.seed,attack=name,
                         source_file=str(source),**score_metrics(ty,score)))
    conf=np.r_[tm.max(axis=1),tn.max(axis=1)]
    # A3 uses the original top-1 confidence as the score. 0.5 is a fixed
    # illustrative threshold; ROC-AUC/TPR are threshold-independent.
    rows.append(dict(method=a.method,client=a.client,seed=a.seed,
                     attack='adversary3_confidence',source_file='none',**score_metrics(ty,conf)))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    csvpath=out/f'{a.client}_seed_{a.seed}_mlleaks.csv'
    with csvpath.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/f'{a.client}_seed_{a.seed}_mlleaks.json').write_text(json.dumps(rows,indent=2))
    print(f"Saved {len(rows)} attacks to {csvpath}")
    for row in rows:print(row['attack'],f"ROC-AUC={row['roc_auc']:.4f}")
    missing=[name for name,src in [('Adversary 1',a.shadow),('Adversary 2',a.transfer)] if not src]
    if missing:print("NOT RUN (missing independent source bundles): "+", ".join(missing))

if __name__=='__main__':main()
