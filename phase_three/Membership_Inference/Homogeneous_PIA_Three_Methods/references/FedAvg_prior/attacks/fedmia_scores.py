
#!/usr/bin/env python3
"""FedMIA CVPR 2025 Eq. 8-12, from measured (T,K,N) arrays.
Input NPZ: loss_measurements, cosine_measurements, membership, target_index.
For FedMIA-I lower loss implies membership: use negative loss.
FedMIA-II higher gradient cosine implies membership: use cosine.
No fabricated scores. Requires candidate measurements from all clients per round.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
def fedmia_scores(measurements, target_index, lower_is_member=False):
    a=np.asarray(measurements,dtype=np.float64)
    if a.ndim!=3: raise ValueError("Expected [rounds, clients, records]")
    t,k,n=a.shape
    if k<3 or not (0<=target_index<k): raise ValueError("Need >=3 clients and valid target")
    if not np.isfinite(a).all(): raise ValueError("Nonfinite measurements")
    if lower_is_member: a=-a
    others=np.delete(a,target_index,axis=1)
    mu=others.mean(axis=1,keepdims=True)
    sd=others.std(axis=1,keepdims=True)
    keep=others<=mu+3*sd
    # Gaussian CDF of target measurement relative to non-target distribution.
    count=keep.sum(axis=1)
    if (count<2).any(): raise ValueError("Too few non-target measurements")
    filtered=np.where(keep,others,0)
    m=filtered.sum(axis=1)/count
    var=(np.where(keep,(others-m[:,None,:])**2,0)).sum(axis=1)/count
    # Degenerate distributions: explicit conservative numerical floor, recorded.
    sigma=np.sqrt(np.maximum(var,1e-12))
    return ndtr((a[:,target_index,:]-m)/sigma).mean(axis=0)
def evaluate(y,scores,method,client,out):
    y=np.asarray(y,dtype=int)
    if len(np.unique(y))!=2: raise ValueError("Need both member and nonmember records")
    fpr,tpr,thresholds=roc_curve(y,scores)
    auc=float(roc_auc_score(y,scores))
    rec={'method':method,'client':client,'n_member':int(y.sum()),
         'n_nonmember':int((1-y).sum()),'roc_auc':auc,
         'attack_accuracy_threshold_0_5':float(accuracy_score(y,np.asarray(scores)>=.5))}
    for v in (.001,.01,.05,.1):
        rec[f'tpr_at_fpr_{v:g}']=float(np.max(tpr[fpr<=v]))
    pd.DataFrame({'fpr':fpr,'tpr':tpr,'threshold':thresholds}).to_csv(out/f'{client}_{method}_roc.csv',index=False)
    pd.DataFrame({'member':y,'score':scores}).to_csv(out/f'{client}_{method}_scores.csv',index=False)
    return rec
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--measurements',required=True,help='NPZ from extract_fedmia_measurements.py')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    z=np.load(a.measurements,allow_pickle=False)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    y=z['membership'];target=int(z['target_index'])
    name=f'client{target+1}'
    results=[]
    for method,key,lower in [('FedMIA-I','loss_measurements',True),('FedMIA-II','cosine_measurements',False)]:
        scores=fedmia_scores(z[key],target,lower)
        results.append(evaluate(y,scores,method,name,out))
    pd.DataFrame(results).to_csv(out/f'{name}_fedmia_summary.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':main()
