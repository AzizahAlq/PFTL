"""Compatibility helpers for the clean MIA run and legacy label-flip experiment.
The clean MIA launcher sets IS_MALICIOUS=0; attack helpers are not exercised there.
"""
import numpy as np

def poison_labels(y, mode, num_classes, rate, seed, source_ids=None, target_id=None):
    y=np.asarray(y).copy(); mode=str(mode).lower()
    if mode in ('none','off','clean') or float(rate)<=0:
        return y,np.array([],dtype=int)
    rng=np.random.default_rng(int(seed))
    candidates=np.arange(len(y))
    if mode in ('targeted','targeted_flip'):
        candidates=np.flatnonzero(np.isin(y,source_ids or []))
    k=min(len(candidates),max(0,int(round(float(rate)*len(candidates)))))
    idx=np.sort(rng.choice(candidates,k,replace=False)) if k else np.array([],dtype=int)
    if mode in ('cyclic','cyclic_flip'):
        y[idx]=(y[idx]+1)%int(num_classes)
    elif mode in ('targeted','targeted_flip'):
        if target_id is None: raise ValueError('target_id required')
        y[idx]=int(target_id)
    elif mode in ('random','random_flip'):
        if int(num_classes)<2: raise ValueError('num_classes must be >=2')
        offsets=rng.integers(1,int(num_classes),size=len(idx))
        y[idx]=(y[idx]+offsets)%int(num_classes)
    else:
        raise ValueError(f'Unsupported label attack: {mode}')
    return y,idx

def poison_shared_upload(weights, global_weights, mode, lam=5.0, seed=0):
    mode=str(mode).lower()
    if mode in ('none','off','clean'):
        return weights
    raise ValueError(f'Update attack {mode!r} is not implemented in this MIA-only compatibility module')

def targeted_attack_metrics(y_true,y_pred,source_ids,target_id):
    true=np.asarray(y_true); pred=np.asarray(y_pred)
    mask=np.isin(true,list(source_ids))
    n=int(mask.sum())
    return {'asr':float(np.mean(pred[mask]==int(target_id))) if n else 0.0,
            'source_recall':float(np.mean(pred[mask]==true[mask])) if n else 0.0,
            'n_source':n}
