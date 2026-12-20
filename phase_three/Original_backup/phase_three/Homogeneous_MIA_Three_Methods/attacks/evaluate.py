#!/usr/bin/env python3
"""Evaluate observed homogeneous MIA measurements; no synthetic measurements.
FedMIA-I: loss, FedMIA-II: cosine. Same three-step all-for-one scoring
as CVPR 2025 FedMIA (Gaussian one-tailed tail, non-target 3-sigma filter,
temporal mean). This is a TensorFlow/NumPy port, not authors' original runtime.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score,roc_curve,accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier

def fedmia(measurements,target,lower_is_member=False):
    a=np.asarray(measurements,dtype=np.float64)
    if a.ndim!=3:raise ValueError("measurements must have shape [rounds,clients,records]")
    if not np.isfinite(a).all():raise ValueError("Nonfinite measurements")
    T,K,N=a.shape
    if K<3 or not 0<=target<K:raise ValueError("Invalid target or client count")
    if lower_is_member:a=-a
    peer=np.delete(a,target,axis=1)
    mu=peer.mean(axis=1,keepdims=True)
    sigma=peer.std(axis=1,keepdims=True)
    mask=peer<=mu+3*sigma
    counts=mask.sum(axis=1)
    if np.any(counts<2):raise ValueError("Insufficient non-target measurements after filter")
    m=np.sum(np.where(mask,peer,0),axis=1)/counts
    v=np.sum(np.where(mask,(peer-m[:,None,:])**2,0),axis=1)/counts
    return ndtr((a[:,target,:]-m)/np.sqrt(np.maximum(v,1e-12))).mean(axis=0)

def metrics(y,score):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    if set(np.unique(y))!={0,1}:raise ValueError("Both member and nonmember required")
    fpr,tpr,_=roc_curve(y,score)
    out={'roc_auc':float(roc_auc_score(y,score)),
         'n_member':int(y.sum()),'n_nonmember':int((1-y).sum())}
    for q in (.001,.01,.05):
        out[f'tpr_at_fpr_{q:g}']=float(np.max(tpr[fpr<=q]))
    return out

def plato_sorted_probabilities(shadow_probs,shadow_y,eval_probs):
    """PLATO uploaded mia.py: sort posterior probabilities, train CatBoost.
    The shadow train/test partition MUST be independent of evaluation candidates.
    """
    try:from catboost import CatBoostClassifier
    except ImportError as e:raise RuntimeError("pip install catboost for PLATO reproduction") from e
    a=np.asarray(shadow_probs,float);b=np.asarray(eval_probs,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1]:raise ValueError("Probability dimensions mismatch")
    if not np.allclose(a.sum(1),1,atol=1e-3) or not np.allclose(b.sum(1),1,atol=1e-3):
        raise ValueError("Expected softmax probabilities, not logits")
    clf=CatBoostClassifier(iterations=200,depth=2,learning_rate=.5,
                            loss_function='Logloss',verbose=False,random_seed=42)
    clf.fit(np.sort(a,axis=1),np.asarray(shadow_y,int))
    return clf.predict_proba(np.sort(b,axis=1))[:,1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measurements',required=True,help='NPZ with membership, target_index, loss_measurements, cosine_measurements')
    p.add_argument('--output',required=True)
    p.add_argument('--method',choices=['PFTL','FedAvg','FedProto'],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--target-client',type=int,default=1)
    p.add_argument('--attacks',nargs='+',choices=['FedMIA-I','FedMIA-II','PLATO'],default=['FedMIA-I','FedMIA-II','PLATO'])
    a=p.parse_args()
    z=np.load(a.measurements,allow_pickle=False)
    required={'membership','target_index'}
    if not required.issubset(z.files):raise ValueError(f'Missing {required-set(z.files)}')
    y=z['membership'];target=int(z['target_index'])
    if target!=a.target_client-1:raise ValueError("Target mismatch")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    results=[]
    for name in a.attacks:
        if name=='FedMIA-I':
            if 'loss_measurements' not in z:raise ValueError('Missing loss_measurements')
            score=fedmia(z['loss_measurements'],target,True)
        elif name=='FedMIA-II':
            if 'cosine_measurements' not in z:raise ValueError('Missing cosine_measurements')
            score=fedmia(z['cosine_measurements'],target,False)
        else:
            need={'shadow_probabilities','shadow_membership','candidate_probabilities'}
            if not need.issubset(z.files):raise ValueError(f'PLATO needs {need-set(z.files)}')
            score=plato_sorted_probabilities(z['shadow_probabilities'],z['shadow_membership'],z['candidate_probabilities'])
        rec={'method':a.method,'seed':a.seed,'client':a.target_client,'attack':name,**metrics(y,score)}
        results.append(rec)
        pd.DataFrame({'membership':y,'score':score}).to_csv(out/f'{name}_scores.csv',index=False)
    pd.DataFrame(results).to_csv(out/'mia_results.csv',index=False)
    print(pd.DataFrame(results).to_string(index=False))
if __name__=='__main__':main()
